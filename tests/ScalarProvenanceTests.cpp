#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/passes/ReadLaneElimination.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "SrtWalkerTestMemory.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {

using namespace Libs::Graphics::ShaderRecompiler::IR;
using Libs::Graphics::ShaderComputeInputInfo;
using Libs::Graphics::ShaderType;

void Check(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename F>
void CheckFatal(F &&function, std::string_view expected, const char *message) {
  try {
    function();
  } catch (const std::runtime_error &error) {
    Check(std::string_view(error.what()).find(expected) !=
              std::string_view::npos,
          message);
    return;
  }
  Check(false, message);
}

struct Fixture {
  Program program;
  ShaderComputeInputInfo compute{};

  explicit Fixture(uint32_t block_count = 1) {
    program.stage = ShaderType::Compute;
    program.shader_hash = 0x12345678u;
    program.user_data_base = 2;
    for (uint32_t index = 0; index < block_count; index++) {
      program.block_storage.push_back(std::make_unique<Block>());
      auto *block = program.block_storage.back().get();
      program.blocks.push_back(block);
      program.blocks.back()->id = index;
    }
  }

  Block &BlockAt(uint32_t index = 0) { return *program.blocks[index]; }

  Value Emit(ValueOpcode opcode, std::initializer_list<Value> args = {},
             uint64_t flags = 0, uint32_t block = 0) {
    return Value(&BlockAt(block).AppendNewInst(opcode, args, flags));
  }

  Value EmitMemory(ValueOpcode opcode, std::initializer_list<Value> args,
                   uint32_t memory, uint32_t pc = 0x40, uint32_t block = 0) {
    MemoryFlags flags{.index = memory, .pc = pc};
    uint64_t bits = 0;
    std::memcpy(&bits, &flags, sizeof(flags));
    return Emit(opcode, args, bits, block);
  }

  uint32_t AddMemory(ResourceKind kind, int32_t offset = 0) {
    MemoryInfo info;
    info.kind = kind;
    info.offset = static_cast<uint32_t>(offset);
    program.memory_info.push_back(info);
    return static_cast<uint32_t>(program.memory_info.size() - 1u);
  }

  void Plan() { TrackResources(program, {}, {}, {.compute = &compute}); }
};

struct TestMemory {
  std::unordered_map<uint64_t, uint32_t> words;
  uint32_t reads = 0;
};

bool ReadMemory(void *userdata, uint64_t address, std::span<uint32_t> values) {
  auto &memory = *static_cast<TestMemory *>(userdata);
  for (auto &value : values) {
    const auto it = memory.words.find(address);
    if (it == memory.words.end()) return false;
    value = it->second;
    address += sizeof(uint32_t);
  }
  memory.reads++;
  return true;
}

// Evaluates the DWORDs of a descriptor source that no resource consumes.
bool EvaluateSource(ResourcePlan &plan, const SrtRuntime &runtime, uint32_t source,
                    DescriptorValue &result) {
  const auto &words = plan.descriptor_sources[source];
  result = {.dword_count = words.dword_count};
  for (uint32_t word = 0; word < words.dword_count; ++word)
    if (!EvaluateSrtValue(plan, runtime, words.dwords[word], result.dwords[word])) return false;
  return true;
}

Value Address(Fixture &fixture, Value low, Value high, uint32_t block = 0) {
  return fixture.Emit(ValueOpcode::GetAddressResource, {low, high}, 0, block);
}

Value RawRead(Fixture &fixture, Value address, Value offset, uint32_t memory,
              uint32_t block = 0) {
  return fixture.EmitMemory(ValueOpcode::LoadAddressU32,
                            {address, offset, Value(0u), Value(true)}, memory,
                            0x80, block);
}

void LoadBuffer(Fixture &fixture, std::array<Value, 4> words) {
  const auto handle = fixture.Emit(ValueOpcode::GetBufferResource,
                                   {words[0], words[1], words[2], words[3]});
  const auto loaded = fixture.EmitMemory(
      ValueOpcode::LoadBufferU32,
      {handle, Value(0u), Value(0u), Value(0u), Value(true)},
      fixture.AddMemory(ResourceKind::Buffer));
  fixture.Emit(ValueOpcode::ReferenceU32, {loaded});
}

void TestImmediateFlatteningAndGvn() {
  Fixture fixture;
  const auto memory = fixture.AddMemory(ResourceKind::ScalarAddress, 0x20);
  const auto first = RawRead(
      fixture, Address(fixture, Value(0x1000u), Value(0u)), Value(0u), memory);
  const auto second = RawRead(
      fixture, Address(fixture, Value(0x1000u), Value(0u)), Value(0u), memory);
  LoadBuffer(fixture, {first, second, Value(16u), Value(0u)});

  fixture.Plan();
  Check(fixture.program.srt_reads.size() == 1,
        "equivalent typed scalar reads were not coalesced");
  Check(fixture.program.memory_info[memory].planning_only,
        "flattened raw read was not kept as a planning-only root");

  TestMemory memory_image{{{0x1020u, 0xfeedbeefu}}};
  FakeGuestMemory fake(ReadMemory, &memory_image);
  std::vector<uint32_t> flat;
  Check(WalkSrt(ExtractResourcePlan(fixture.program), {}, flat, nullptr), "flattened SRT walk failed");
  Check(flat == std::vector<uint32_t>{0xfeedbeefu} && memory_image.reads == 1,
        "flattened SRT did not evaluate its canonical read once");
}

void TestRawScalarComponentAlignment() {
  Fixture fixture;
  const auto memory = fixture.AddMemory(ResourceKind::ScalarAddress, 2);
  const auto read = RawRead(
      fixture, Address(fixture, Value(0x1003u), Value(0u)), Value(2u), memory);
  LoadBuffer(fixture, {read, Value(0u), Value(16u), Value(0u)});
  fixture.Plan();

  TestMemory memory_image{{{0x1000u, 0x12345678u}}};
  FakeGuestMemory fake(ReadMemory, &memory_image);
  std::vector<uint32_t> flat;
  Check(WalkSrt(ExtractResourcePlan(fixture.program), {}, flat, nullptr), "raw scalar SRT walk failed");
  Check(
      flat == std::vector<uint32_t>{0x12345678u} && memory_image.reads == 1,
      "raw scalar base, immediate, and offset were not aligned independently");
}

void TestScalarMemoryDomainMismatchFails() {
  Fixture raw;
  const auto raw_memory = raw.AddMemory(ResourceKind::ScalarBuffer);
  RawRead(raw, Address(raw, Value(0x1000u), Value(0u)), Value(0u), raw_memory);
  CheckFatal([&] { raw.Plan(); },
             "incompatible scalar memory metadata",
             "raw scalar load accepted descriptor-buffer metadata");

  Fixture buffer;
  const auto buffer_memory = buffer.AddMemory(ResourceKind::ScalarAddress);
  const auto resource =
      buffer.Emit(ValueOpcode::GetBufferResource,
                  {Value(0x1000u), Value(0u), Value(16u), Value(0u)});
  buffer.EmitMemory(ValueOpcode::ReadConstBuffer, {resource, Value(0u)},
                    buffer_memory);
  CheckFatal([&] { buffer.Plan(); },
             "incompatible scalar memory metadata",
             "descriptor scalar load accepted raw-address metadata");
}

void TestDynamicReadRemainsTyped() {
  Fixture fixture;
  const auto memory = fixture.AddMemory(ResourceKind::ScalarAddress);
  const auto offset = fixture.Emit(ValueOpcode::GetUserData,
                                   {Value(static_cast<ScalarReg>(2))});
  const auto read = RawRead(
      fixture, Address(fixture, Value(0x1000u), Value(0u)), offset, memory);
  LoadBuffer(fixture, {read, Value(0u), Value(16u), Value(0u)});

  fixture.Plan();
  Check(fixture.program.srt_reads.empty() &&
            read.ResolveInstruction()->GetOpcode() == ValueOpcode::LoadAddressU32 &&
            !fixture.program.memory_info[memory].planning_only,
        "dynamic scalar read received a fake flattened slot");
}

void TestNestedSrtWalk() {
  Fixture fixture;
  const auto memory = fixture.AddMemory(ResourceKind::ScalarAddress);
  const auto pointer = RawRead(
      fixture, Address(fixture, Value(0x1000u), Value(0u)), Value(0u), memory);
  const auto value =
      RawRead(fixture, Address(fixture, pointer, Value(0u)), Value(0u), memory);
  LoadBuffer(fixture, {value, Value(0u), Value(16u), Value(0u)});
  fixture.Plan();

  TestMemory memory_image{{{0x1000u, 0x2000u}, {0x2000u, 0xabcdef01u}}};
  FakeGuestMemory fake(ReadMemory, &memory_image);
  std::vector<uint32_t> flat;
  Check(WalkSrt(ExtractResourcePlan(fixture.program), {}, flat, nullptr), "nested SRT walk failed");
  Check(flat == std::vector<uint32_t>({0x2000u, 0xabcdef01u}),
        "nested typed SRT reads were not evaluated in dependency order");
}

void TestShaderBaseAndUserData() {
  Fixture fixture;
  const auto base = fixture.Emit(ValueOpcode::GetShaderBase);
  const auto low =
      fixture.Emit(ValueOpcode::CompositeExtractU64, {base, Value(0u)});
  const auto high =
      fixture.Emit(ValueOpcode::CompositeExtractU64, {base, Value(1u)});
  const auto user = fixture.Emit(ValueOpcode::GetUserData,
                                 {Value(static_cast<ScalarReg>(2))});
  const auto sum = fixture.Emit(ValueOpcode::IAdd32, {user, Value(4u)});

  fixture.program.descriptor_sources.push_back(
      {.dwords = {low, high, sum}, .dword_count = 3});

  const std::array user_data{0x20u};
  SrtRuntime runtime{.user_data = user_data,
                     .shader_base = 0x12345678abcdef00ull};
  auto plan = ExtractResourcePlan(fixture.program);
  DescriptorValue result;
  Check(EvaluateSource(plan, runtime, 0, result),
        "shader-relative descriptor evaluation failed");
  Check(result.dword_count == 3 && result.dwords[0] == 0xabcdef00u &&
            result.dwords[1] == 0x12345678u && result.dwords[2] == 0x24u,
        "shader-relative typed descriptor expression evaluated incorrectly");
}

void TestCarryAndBitFields() {
  Fixture fixture;
  const auto low = fixture.Emit(ValueOpcode::IAdd32, {Value(0xffffffffu), Value(2u)});
  const auto carry = fixture.Emit(ValueOpcode::ULessThan32, {low, Value(0xffffffffu)});
  const auto high = fixture.Emit(ValueOpcode::SelectU32, {carry, Value(1u), Value(0u)});
  const auto inserted =
      fixture.Emit(ValueOpcode::BitFieldInsert,
                   {Value(0u), Value(0x89abcdefu), Value(0u), Value(32u)});
  const auto sign = fixture.Emit(ValueOpcode::BitFieldSExtract,
                                 {Value(0x000000f0u), Value(4u), Value(4u)});

  fixture.program.descriptor_sources.push_back(
      {.dwords = {low, high, inserted, sign}, .dword_count = 4});

  auto plan = ExtractResourcePlan(fixture.program);
  DescriptorValue result;
  Check(EvaluateSource(plan, {}, 0, result),
        "carry and bit-field descriptor evaluation failed");
  Check(result.dwords[0] == 1u && result.dwords[1] == 1u &&
            result.dwords[2] == 0x89abcdefu && result.dwords[3] == 0xffffffffu,
        "typed carry or bit-field runtime evaluation is incorrect");
}

void TestInvariantAndDivergentPhi() {
  Fixture fixture(3);
  auto &invariant = fixture.BlockAt(2).AppendNewInst(ValueOpcode::Phi);
  invariant.SetFlags(Type::U32);
  invariant.AddPhiOperand(&fixture.BlockAt(0), Value(7u));
  invariant.AddPhiOperand(&fixture.BlockAt(1), Value(7u));
  auto &divergent = fixture.BlockAt(2).AppendNewInst(ValueOpcode::Phi);
  divergent.SetFlags(Type::U32);
  divergent.AddPhiOperand(&fixture.BlockAt(0), Value(7u));
  divergent.AddPhiOperand(&fixture.BlockAt(1), Value(9u));

  fixture.program.descriptor_sources.push_back(
      {.dwords = {Value(&invariant)}, .dword_count = 1});
  fixture.program.descriptor_sources.push_back(
      {.dwords = {Value(&divergent)}, .dword_count = 1});

  auto plan = ExtractResourcePlan(fixture.program);
  DescriptorValue result;
  Check(EvaluateSource(plan, {}, 0, result) &&
            result.dwords[0] == 7u,
        "loop-invariant typed phi was rejected");
  Check(!EvaluateSource(plan, {}, 1, result),
        "divergent phi was accepted");
}

void TestOperandMutationLifecycle() {
  Fixture fixture(6);
  const auto definition = fixture.Emit(ValueOpcode::IAdd32, {Value(0x55u), Value(0u)});
  auto *source = definition.TryInstruction();
  const auto inserted = fixture.Emit(ValueOpcode::BitFieldInsert,
      {definition, definition, Value(4u), Value(4u)});
  auto *consumer = inserted.TryInstruction();
  Check(source->Uses() == std::vector<Use>({{consumer, 0}, {consumer, 1}}),
        "inline operands lost distinct reverse-use indices");
  consumer->SetArg(0, definition);
  Check(source->UseCount() == 2, "re-setting an operand to its value duplicated its use");
  consumer->SetArg(1, Value(3u));
  Check(source->UseCount() == 1, "inline operand mutation did not detach its old use");
  source->ReplaceUsesWith(Value(0xaau));
  uint32_t result = 0;
  Check(source->UseCount() == 0 &&
            EvaluateSrtValue(fixture.program, {}, inserted, result) && result == 0x3au,
        "inline operand replacement changed the evaluated value");

  for (const auto opcode : {ValueOpcode::GetImageResource, ValueOpcode::MakeImageAddress}) {
    auto &large = fixture.program.value_storage.emplace_back(opcode);
    auto &replacement = fixture.program.value_storage.emplace_back(opcode);
    const auto count = large.NumArgs();
    for (size_t index = 0; index < count; ++index) {
      large.SetArg(index, definition);
      replacement.SetArg(index, Value(static_cast<uint32_t>(index)));
    }
    const auto user = fixture.Emit(ValueOpcode::Identity, {Value(&large)}, 0, 1);
    Check(source->UseCount() == count, "large operands lost reverse-use indices");
    large.ReplaceUsesWith(Value(&replacement));
    Check(source->UseCount() == 0 && large.GetOpcode() == ValueOpcode::Identity &&
              large.NumArgs() == 1 && large.Arg(0) == Value(&replacement) &&
              user.Resolve() == Value(&replacement) && replacement.UseCount() == 2,
          "large operand replacement did not preserve users or detach old operands");
    large.Invalidate();
    large.Invalidate();
    Check(large.NumArgs() == 0 && replacement.UseCount() == 1,
          "repeated invalidation detached a surviving large-value user");
  }

  auto &phi = fixture.BlockAt(5).AppendNewInst(ValueOpcode::Phi);
  phi.SetFlags(Type::U32);
  for (size_t index = 0; index < 5; ++index) {
    phi.AddPhiOperand(&fixture.BlockAt(index), definition);
  }
  phi.SetArg(3, Value(7u));
  Check(phi.NumArgs() == 5 && phi.NumPhiBlocks() == 5 && source->UseCount() == 4,
        "Phi mutation lost its incoming values or reverse uses");
  for (size_t index = 0; index < 5; ++index) {
    Check(phi.PhiBlock(index) == &fixture.BlockAt(index),
          "Phi mutation changed an incoming predecessor");
  }
  const auto sum = fixture.Emit(ValueOpcode::IAdd32, {Value(&phi), Value(5u)}, 0, 5);
  phi.ReplaceUsesWith(Value(6u));
  Check(source->UseCount() == 0 && phi.NumPhiBlocks() == 0 && phi.NumArgs() == 1 &&
            EvaluateSrtValue(fixture.program, {}, sum, result) && result == 11,
        "Phi replacement retained incoming uses or changed the consumer value");
}

void TestReplacementKeepsUseOrder() {
  Fixture fixture(2);
  const auto base = fixture.Emit(ValueOpcode::IAdd32, {Value(1u), Value(2u)});
  auto *before = fixture.Emit(ValueOpcode::IAdd32, {base, Value(3u)}).TryInstruction();
  auto *identity = fixture.Emit(ValueOpcode::Identity, {base}).TryInstruction();
  auto *pair = fixture.Emit(ValueOpcode::IAdd32, {Value(identity), Value(identity)}).TryInstruction();
  auto *after = fixture.Emit(ValueOpcode::IAdd32, {Value(4u), base}).TryInstruction();
  auto &large = fixture.program.value_storage.emplace_back(ValueOpcode::GetImageResource);
  const auto last = large.NumArgs() - 1;
  large.SetArg(last, Value(identity));
  identity->ReplaceUsesWith(base, false);
  Check(!identity->HasUses() && identity->NumArgs() == 0 && pair->Arg(0) == base &&
            pair->Arg(1) == base && large.Arg(last) == base &&
            base.TryInstruction()->Uses() ==
                std::vector<Use>({{before, 0}, {after, 1}, {pair, 0}, {pair, 1}, {&large, last}}),
        "identity removal lost or reordered the uses of its argument");

  auto &phi = fixture.BlockAt(1).AppendNewInst(ValueOpcode::Phi);
  phi.SetFlags(Type::U32);
  phi.AddPhiOperand(&fixture.BlockAt(0), Value(after));
  phi.AddPhiOperand(&fixture.BlockAt(1), Value(&phi));
  auto *user = fixture.Emit(ValueOpcode::IAdd32, {Value(&phi), Value(&phi)}, 0, 1).TryInstruction();
  phi.ReplaceUsesWith(Value(after));
  Check(phi.GetOpcode() == ValueOpcode::Identity && phi.Arg(0) == Value(after) && !phi.HasUses() &&
            user->Arg(0) == Value(after) && user->Arg(1) == Value(after) &&
            after->Uses() == std::vector<Use>({{user, 0}, {user, 1}, {&phi, 0}}),
        "self-referencing Phi replacement kept a use of itself or reordered the moved uses");
}

void TestControlDependentStandaloneLoadStaysTyped() {
  Fixture fixture(3);
  const auto memory = fixture.AddMemory(ResourceKind::ScalarAddress);
  auto &base = fixture.BlockAt(2).AppendNewInst(ValueOpcode::Phi);
  base.SetFlags(Type::U32);
  base.AddPhiOperand(&fixture.BlockAt(0), Value(0x1000u));
  base.AddPhiOperand(&fixture.BlockAt(1), Value(0x2000u));
  const auto read =
      RawRead(fixture, Address(fixture, Value(&base), Value(0u), 2), Value(0u),
              memory, 2);
  fixture.Emit(ValueOpcode::ReferenceU32, {read}, 0, 2);
  fixture.Plan();
  Check(fixture.program.srt_reads.empty() &&
            read.ResolveInstruction()->GetOpcode() ==
                ValueOpcode::LoadAddressU32 &&
            !fixture.program.memory_info[memory].planning_only,
        "control-dependent standalone scalar load was flattened into a host "
        "snapshot");
}

void TestRuntime64BitDescriptorOps() {
  Fixture fixture;
  const auto shifted = fixture.Emit(ValueOpcode::ShiftLeftLogical64,
                                    {Value(uint64_t{0x1234u}), Value(32u)});
  const auto masked =
      fixture.Emit(ValueOpcode::BitwiseAnd64,
                   {shifted, Value(uint64_t{0x0000ffff00000000ull})});
  const auto combined = fixture.Emit(
      ValueOpcode::IAdd64, {masked, Value(uint64_t{0x000000010000abcdull})});
  const auto low =
      fixture.Emit(ValueOpcode::CompositeExtractU64, {combined, Value(0u)});
  const auto high =
      fixture.Emit(ValueOpcode::CompositeExtractU64, {combined, Value(1u)});

  fixture.program.descriptor_sources.push_back(
      {.dwords = {low, high}, .dword_count = 2});

  auto plan = ExtractResourcePlan(fixture.program);
  DescriptorValue result;
  Check(EvaluateSource(plan, {}, 0, result) &&
            result.dwords[0] == 0xabcdu && result.dwords[1] == 0x1235u,
        "64-bit typed descriptor arithmetic evaluation is incorrect");
}

void TestUniformFirstLaneSamplerLod() {
  Fixture fixture;
  const auto active = fixture.Emit(
      ValueOpcode::IEqual32, {fixture.Emit(ValueOpcode::LaneId), Value(0u)});
  const auto stale = fixture.Emit(
      ValueOpcode::GetVectorRegister, {Value(static_cast<VectorReg>(0))});
  const auto write = [&](Value value, Value previous) {
    return fixture.Emit(ValueOpcode::SelectU32, {active, value, previous});
  };
  const auto user = fixture.Emit(
      ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(8))});
  const auto as_float = fixture.Emit(ValueOpcode::ConvertF32U32, {user});
  const auto initial = write(
      fixture.Emit(ValueOpcode::BitCastU32F32, {as_float}), stale);
  const auto initial_float =
      fixture.Emit(ValueOpcode::BitCastF32U32, {initial});
  const auto scaled = fixture.Emit(ValueOpcode::FPMul32,
                                   {Value::F32(256.0f), initial_float});
  const auto scaled_write = write(
      fixture.Emit(ValueOpcode::BitCastU32F32, {scaled}), initial);
  const auto scaled_float =
      fixture.Emit(ValueOpcode::BitCastF32U32, {scaled_write});
  const auto nan = fixture.Emit(ValueOpcode::FPIsNan32, {scaled_float});
  const auto low = fixture.Emit(ValueOpcode::FPOrdLessThanEqual32,
                                {scaled_float, Value::F32(0.0f)});
  const auto high = fixture.Emit(ValueOpcode::FPOrdGreaterThanEqual32,
                                 {scaled_float, Value::F32(4294967296.0f)});
  const auto truncated = fixture.Emit(ValueOpcode::FPTrunc32, {scaled_float});
  const auto safe_low = fixture.Emit(
      ValueOpcode::SelectF32,
      {fixture.Emit(ValueOpcode::LogicalOr, {nan, low}), Value::F32(0.0f),
       truncated});
  const auto safe = fixture.Emit(
      ValueOpcode::SelectF32,
      {high, Value::F32(4294967040.0f), safe_low});
  const auto converted = fixture.Emit(ValueOpcode::ConvertU32F32, {safe});
  const auto saturated = write(
      fixture.Emit(ValueOpcode::SelectU32,
                   {high, Value(UINT32_MAX), converted}),
      scaled_write);
  const auto lod = fixture.Emit(ValueOpcode::UMin32,
                                {saturated, Value(0xfffu)});
  const auto lod_write = write(lod, saturated);
  const auto masked = fixture.Emit(ValueOpcode::BitwiseAnd32,
                                   {lod_write, Value(0xfffu)});
  const auto masked_write = write(masked, lod_write);
  const auto packed = write(
      fixture.Emit(
          ValueOpcode::BitwiseOr32,
          {fixture.Emit(ValueOpcode::ShiftLeftLogical32,
                        {masked_write, Value(12u)}),
           masked_write}),
      masked_write);
  const auto first = fixture.Emit(ValueOpcode::ReadFirstLane,
                                  {packed, active});
  const auto divergent = fixture.Emit(
      ValueOpcode::ReadFirstLane, {stale, active});

  Check(ValidateRuntimeValue(fixture.program, first),
        "uniform sampler LOD construction was rejected");
  Check(!ValidateRuntimeValue(fixture.program, divergent),
        "divergent first-lane value was accepted as uniform");
  fixture.program.descriptor_sources.push_back(
      {.dwords = {first}, .dword_count = 1});

  std::array<uint32_t, 7> user_data{};
  user_data[6] = 3u;
  SrtRuntime runtime{.user_data = user_data};
  auto plan = ExtractResourcePlan(fixture.program);
  DescriptorValue result;
  Check(EvaluateSource(plan, runtime, 0, result) &&
            result.dwords[0] == 0x00300300u,
        "uniform sampler LOD evaluated incorrectly");
  user_data[6] = 20u;
  Check(EvaluateSource(plan, runtime, 0, result) &&
            result.dwords[0] == 0x00ffffffu,
        "uniform sampler LOD clamp evaluated incorrectly");
}

void TestFloatComparisonDescriptorInputs() {
  struct Input {
    uint32_t bits;
    uint32_t less_equal;
    uint32_t greater_equal;
  };
  constexpr std::array inputs = {
      Input{0x00000001u, 0, 1}, Input{0x80000001u, 1, 0},
      Input{0x007fffffu, 0, 1}, Input{0x807fffffu, 1, 0},
      Input{0x00800000u, 0, 1}, Input{0x80800000u, 1, 0},
      Input{0x00000000u, 1, 1}, Input{0x80000000u, 1, 1},
      Input{0x7fc00000u, 0, 0}};
  for (const bool flush : {false, true}) {
    Fixture fixture;
    const auto user = fixture.Emit(
        ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(2))});
    const auto value = fixture.Emit(ValueOpcode::BitCastF32U32, {user});
    const auto less_equal = fixture.Emit(ValueOpcode::FPOrdLessThanEqual32,
                                         {value, Value::F32(0.0f)});
    const auto greater_equal = fixture.Emit(ValueOpcode::FPOrdGreaterThanEqual32,
                                            {value, Value::F32(0.0f)});
    less_equal.Instruction()->SetFlags(FPCompareFlags{flush});
    greater_equal.Instruction()->SetFlags(FPCompareFlags{flush});
    const auto low = fixture.Emit(ValueOpcode::SelectU32,
                                  {less_equal, Value(1u), Value(0u)});
    const auto high = fixture.Emit(ValueOpcode::SelectU32,
                                   {greater_equal, Value(1u), Value(0u)});
    fixture.program.descriptor_sources.push_back(
        {.dwords = {low, high}, .dword_count = 2});

    auto plan = ExtractResourcePlan(fixture.program);
    for (size_t index = 0; index < inputs.size(); index++) {
      const auto &input = inputs[index];
      const std::array user_data{input.bits};
      DescriptorValue result;
      Check(EvaluateSource(plan, {.user_data = user_data}, 0, result) &&
                result.dwords[0] == (flush && index < 4 ? 1 : input.less_equal) &&
                result.dwords[1] == (flush && index < 4 ? 1 : input.greater_equal),
            "descriptor comparison disagrees with native FP32 input mode");
    }
  }
}

void TestSignedConversionDescriptorInputs() {
  // 3.75 and -3.75 truncate, the largest float below 2^31 converts exactly, 2^31 and +inf
  // saturate up, -2^31 and -1e10 saturate down, and -0.0, a denormal and both NaNs read zero.
  constexpr std::array<std::pair<uint32_t, uint32_t>, 11> inputs = {{
      {0x40700000u, 3u},          {0xc0700000u, 0xfffffffdu}, {0x4effffffu, 0x7fffff80u},
      {0x4f000000u, 0x7fffffffu}, {0x7f800000u, 0x7fffffffu}, {0xcf000000u, 0x80000000u},
      {0xd01502f9u, 0x80000000u}, {0x80000000u, 0u},          {0x00000001u, 0u},
      {0x7fc00000u, 0u},          {0xffc00000u, 0u}}};
  Fixture fixture;
  const auto user = fixture.Emit(
      ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(2))});
  const auto converted = fixture.Emit(
      ValueOpcode::ConvertS32F32, {fixture.Emit(ValueOpcode::BitCastF32U32, {user})});
  Check(ValidateRuntimeValue(fixture.program, converted),
        "signed float conversion was rejected as a runtime value");
  fixture.program.descriptor_sources.push_back(
      {.dwords = {converted}, .dword_count = 1});

  auto plan = ExtractResourcePlan(fixture.program);
  for (const auto [bits, expected] : inputs) {
    const std::array user_data{bits};
    DescriptorValue result;
    Check(EvaluateSource(plan, {.user_data = user_data}, 0, result) &&
              result.dwords[0] == expected,
          "descriptor signed conversion disagrees with the native conversion");
  }
}

void TestSharedIntegerRuntimeDependencies() {
  Fixture fixture;
  const auto lane = fixture.Emit(ValueOpcode::LaneId);
  const auto active =
      fixture.Emit(ValueOpcode::IEqual32, {lane, Value(0u)});
  const auto shared = [&](Value value) {
    for (uint32_t level = 0; level < 36; level++) {
      const auto left = fixture.Emit(ValueOpcode::IAdd32, {value, Value(1u)});
      const auto right = fixture.Emit(ValueOpcode::IMul32, {value, Value(3u)});
      value = fixture.Emit(ValueOpcode::BitwiseXor32, {left, right});
    }
    return value;
  };
  Check(ValidateRuntimeValue(fixture.program, shared(Value(42u)),
                             RuntimeValueType::Integer),
        "shared uniform integer dependencies were rejected");
  const auto inactive = shared(lane);
  const auto selected = fixture.Emit(
      ValueOpcode::SelectU32, {active, Value(42u), inactive});
  const auto first =
      fixture.Emit(ValueOpcode::ReadFirstLane, {selected, active});
  Check(ValidateRuntimeValue(fixture.program, first, RuntimeValueType::Integer),
        "shared integer dependencies behind an inactive arm were rejected");

  const auto uniform_use = fixture.Emit(ValueOpcode::IAdd32, {first, inactive});
  Check(!ValidateRuntimeValue(fixture.program, uniform_use,
                              RuntimeValueType::Integer),
        "integer-only dependency acceptance was reused as uniform acceptance");

  const auto other_active =
      fixture.Emit(ValueOpcode::IEqual32, {lane, Value(1u)});
  const auto other_first =
      fixture.Emit(ValueOpcode::ReadFirstLane, {selected, other_active});
  const auto both = fixture.Emit(ValueOpcode::IAdd32, {first, other_first});
  Check(!ValidateRuntimeValue(fixture.program, both, RuntimeValueType::Integer),
        "uniform acceptance was reused across different execution masks");

  const auto floating =
      fixture.Emit(ValueOpcode::BitCastU32F32, {Value::F32(1.f)});
  const auto mixed =
      fixture.Emit(ValueOpcode::BitwiseOr32, {inactive, floating});
  selected.ResolveInstruction()->SetArg(2, mixed);
  Check(!ValidateRuntimeValue(fixture.program, first, RuntimeValueType::Integer),
        "shared integer dependencies hid a floating-point sibling");

  const auto condition = fixture.Emit(ValueOpcode::IEqual32, {Value(0u), Value(1u)});
  const auto cyclic = fixture.Emit(ValueOpcode::SelectU32, {condition, Value(1u), Value(0u)});
  const auto masked = fixture.Emit(ValueOpcode::ReadFirstLane, {cyclic, condition});
  cyclic.Instruction()->SetArg(2, masked);
  Check(ValidateRuntimeValue(fixture.program, masked) &&
            !ValidateRuntimeValue(fixture.program, fixture.Emit(ValueOpcode::IAdd32, {masked, cyclic})),
        "a completed masked lane read hid a cycle in an unmasked use");
}

// Without results kept per EXEC mask, and above lane reads, these take about 2^36 visits.
void TestSharedMaskedRuntimeValues() {
  Fixture fixture;
  const auto lane = fixture.Emit(ValueOpcode::LaneId);
  const auto active = fixture.Emit(ValueOpcode::IEqual32, {lane, Value(0u)});
  const auto other = fixture.Emit(ValueOpcode::IEqual32, {lane, Value(1u)});
  const auto shared = [&](Value value) {
    for (uint32_t level = 0; level < 36; level++) {
      const auto left = fixture.Emit(ValueOpcode::IAdd32, {value, Value(1u)});
      const auto right = fixture.Emit(ValueOpcode::IMul32, {value, Value(3u)});
      value = fixture.Emit(ValueOpcode::BitwiseXor32, {left, right});
    }
    return value;
  };
  const auto selected =
      fixture.Emit(ValueOpcode::SelectU32, {active, Value(42u), lane});
  const auto masked = shared(selected);
  const auto first =
      fixture.Emit(ValueOpcode::ReadFirstLane, {masked, active});
  const auto second =
      fixture.Emit(ValueOpcode::ReadFirstLane, {masked, other});
  // Nothing below this lane read is slow, so only the values above it can be.
  const auto above = shared(
      fixture.Emit(ValueOpcode::ReadFirstLane, {selected, active}));
  for (const auto type : {RuntimeValueType::Any, RuntimeValueType::Integer}) {
    RuntimeValueValidator reused(fixture.program, type);
    for (uint32_t round = 0; round < 2; round++) {
      Check(reused.Validate(first) && reused.Validate(above),
            "shared values under an EXEC mask or above a lane read were rejected");
      Check(!reused.Validate(second) && !reused.Validate(masked),
            "a result was reused under another EXEC mask or without one");
    }
  }
}

// A result found inside a cycle must not be reused outside it.
void TestReusedCyclicRuntimeValues() {
  for (const bool mask_first : {true, false}) {
    // The back edge runs through an SRT read and a lane read's mask.
    Fixture fixture;
    const auto user = fixture.Emit(ValueOpcode::GetUserData,
                                   {Value(static_cast<ScalarReg>(2))});
    const auto read = fixture.Emit(
        ValueOpcode::ReadConst,
        {fixture.Emit(ValueOpcode::GetSrtResource), Value(0u)});
    const auto mask = fixture.Emit(ValueOpcode::IEqual32, {user, read});
    const auto first = fixture.Emit(ValueOpcode::ReadFirstLane, {user, mask});
    fixture.program.srt_reads = {{first, 0}};
    const auto check = [&](auto &&validate) {
      const bool mask_valid = !mask_first || validate(mask);
      const bool first_valid = validate(first);
      Check(mask_valid && !first_valid && validate(mask),
            "an SRT read or lane mask hid a cycle");
    };
    RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
    check([&](Value value) { return reused.Validate(value); });
    check([&](Value value) {
      return ValidateRuntimeValue(fixture.program, value,
                                  RuntimeValueType::Integer);
    });
  }

  Fixture fixture;
  const auto user = fixture.Emit(ValueOpcode::GetUserData,
                                 {Value(static_cast<ScalarReg>(2))});
  const auto selected =
      fixture.Emit(ValueOpcode::SelectU32, {Value(true), user, user});
  const auto outer =
      fixture.Emit(ValueOpcode::ReadFirstLane, {selected, Value(true)});
  const auto inner =
      fixture.Emit(ValueOpcode::ReadFirstLane, {outer, Value(true)});
  selected.Instruction()->SetArg(2, inner);
  RuntimeValueValidator reused(fixture.program, RuntimeValueType::Any);
  Check(reused.Validate(outer) && !reused.Validate(selected) &&
            reused.Validate(outer) &&
            !ValidateRuntimeValue(fixture.program, selected),
        "a masked result hid a cycle in a later unmasked run");
}

// The validator's rules for the opcodes below, without keeping any results.
class ReferenceValidator {
public:
  explicit ReferenceValidator(bool integer) : m_integer(integer) {}

  bool Validate(Value value, bool uniform = true, Value mask = {}) {
    value = value.Resolve();
    const auto *inst = value.TryInstruction();
    if (inst == nullptr) return true;
    if (uniform && !mask.IsEmpty() && value == mask) return true;
    if (!m_visiting.insert(inst).second) return !uniform;
    const bool valid = ValidateInst(*inst, uniform, mask);
    m_visiting.erase(inst);
    return valid;
  }

private:
  bool ValidateInst(const Inst &inst, bool uniform, Value mask) {
    const auto op = inst.GetOpcode();
    if (uniform) {
      if (op == ValueOpcode::LaneId) return false;
      if (op == ValueOpcode::GetUserData) return true;
      if (op == ValueOpcode::ReadFirstLane) {
        return (!m_integer || Validate(inst.Arg(1), false)) &&
               Validate(inst.Arg(0), true, inst.Arg(1).Resolve());
      }
      if (op == ValueOpcode::SelectU32 && !mask.IsEmpty() &&
          inst.Arg(0).Resolve() == mask) {
        return (!m_integer || Validate(inst.Arg(2), false)) &&
               Validate(inst.Arg(1), true, mask);
      }
    }
    for (size_t index = 0; index < inst.NumArgs(); index++) {
      if (!Validate(inst.Arg(index), uniform, mask)) return false;
    }
    return true;
  }

  bool m_integer;
  std::unordered_set<const Inst *> m_visiting;
};

// New and reused validators must agree with the reference, in any order.
void TestReusedRuntimeValidator() {
  uint32_t state = 1;
  const auto random = [&](size_t count) {
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return static_cast<size_t>(state % count);
  };
  size_t accepted = 0, rejected = 0;
  for (uint32_t graph = 0; graph < 1600; graph++) {
    Fixture fixture;
    // Later graphs also get phis, SRT reads and floats. The reference does not know them, and it
    // keeps no results within a run, which matters for cycles through SRT values. There, reused
    // validators must agree with new ones, which never classify.
    const bool mixed = graph >= 400;
    const auto lane = fixture.Emit(ValueOpcode::LaneId);
    const std::array<Value, 4> masks{
        fixture.Emit(ValueOpcode::IEqual32, {lane, Value(0u)}),
        fixture.Emit(ValueOpcode::IEqual32, {lane, Value(1u)}),
        fixture.Emit(ValueOpcode::IEqual32, {Value(2u), Value(2u)}),
        Value(true)};
    std::vector<Value> values{
        Value(7u), lane,
        fixture.Emit(ValueOpcode::GetUserData,
                     {Value(static_cast<ScalarReg>(2))})};
    std::vector<Value> selects;
    std::vector<Value> phis;
    const auto resource = fixture.Emit(ValueOpcode::GetSrtResource);
    for (uint32_t index = 0; index < 14; index++) {
      const auto left = values[random(values.size())];
      const auto right = values[random(values.size())];
      const auto mask = masks[random(masks.size())];
      if (mixed && random(3) == 0) {
        const auto kind = random(6);
        if (kind < 3) {
          auto &phi = fixture.BlockAt().AppendNewInst(ValueOpcode::Phi);
          phi.SetFlags(Type::U32);
          phi.AddPhiOperand(&fixture.BlockAt(), left);
          phi.AddPhiOperand(&fixture.BlockAt(), kind == 0 ? right : left);
          phis.push_back(Value(&phi));
          values.push_back(phis.back());
        } else if (kind < 5) {
          const auto slot =
              static_cast<uint32_t>(fixture.program.srt_reads.size());
          fixture.program.srt_reads.push_back({left, slot});
          values.push_back(
              fixture.Emit(ValueOpcode::ReadConst, {resource, Value(slot)}));
        } else {
          values.push_back(fixture.Emit(ValueOpcode::BitCastU32F32,
                                        {Value::F32(1.f)}));
        }
        continue;
      }
      switch (random(4)) {
      case 0:
        values.push_back(fixture.Emit(ValueOpcode::IAdd32, {left, right}));
        break;
      case 1:
        values.push_back(fixture.Emit(ValueOpcode::ReadFirstLane, {left, mask}));
        break;
      default:
        values.push_back(
            fixture.Emit(ValueOpcode::SelectU32, {mask, left, right}));
        selects.push_back(values.back());
        break;
      }
    }
    // Half of the graphs get back edges.
    for (uint32_t edge = 0;
         graph % 2u != 0 && edge < 2 && !selects.empty(); edge++) {
      auto *select = selects[random(selects.size())].Instruction();
      const auto arg = 1 + random(2);
      select->SetArg(arg, values[random(values.size())]);
    }
    if (graph % 2u != 0) {
      for (const auto phi : phis) {
        phi.Instruction()->SetArg(1, values[random(values.size())]);
      }
      // Cycles can also run through an SRT value.
      if (!fixture.program.srt_reads.empty() && random(2) == 0) {
        fixture.program.srt_reads[random(fixture.program.srt_reads.size())]
            .value = values[random(values.size())];
      }
    }
    for (const auto type : {RuntimeValueType::Any, RuntimeValueType::Integer}) {
      RuntimeValueValidator reused(fixture.program, type);
      for (uint32_t query = 0; query < 40; query++) {
        const auto value = values[random(values.size())];
        const bool expected =
            mixed ? ValidateRuntimeValue(fixture.program, value, type)
                  : ReferenceValidator(type == RuntimeValueType::Integer)
                        .Validate(value);
        (expected ? accepted : rejected)++;
        Check(mixed || ValidateRuntimeValue(fixture.program, value, type) == expected,
              "a new validator disagrees with the reference");
        Check(reused.Validate(value) == expected,
              "a reused validator disagrees with the reference or a new one");
      }
    }
  }
  Check(accepted > 1000 && rejected > 1000,
        "the random graphs do not cover both results");
}

// Dependencies in a loop are classified together, so the order of the queries must not matter:
// a float one value reaches rejects only the values that lead to it.
void TestClassifiedLoopDependencies() {
  for (const bool reversed : {false, true}) {
    Fixture fixture;
    const auto lane = fixture.Emit(ValueOpcode::LaneId);
    const auto loop = [&](Value entry) {
      auto &phi = fixture.BlockAt().AppendNewInst(ValueOpcode::Phi);
      phi.SetFlags(Type::U32);
      phi.AddPhiOperand(&fixture.BlockAt(), entry);
      std::vector<Value> body{Value(&phi)};
      for (uint32_t index = 0; index < 200; index++) {
        body.push_back(
            fixture.Emit(ValueOpcode::IAdd32, {body.back(), Value(index)}));
      }
      phi.AddPhiOperand(&fixture.BlockAt(), body.back());
      return body;
    };
    const auto clean = loop(lane);
    const auto floating = loop(
        fixture.Emit(ValueOpcode::BitCastU32F32, {Value::F32(1.f)}));
    const auto after =
        fixture.Emit(ValueOpcode::IAdd32, {clean.back(), floating.back()});
    struct Query {
      Value value;
      bool accepted;
    };
    std::vector<Query> queries;
    const auto add = [&](Value mask_source, bool accepted) {
      const auto mask =
          fixture.Emit(ValueOpcode::IEqual32, {mask_source, Value(0u)});
      queries.push_back(
          {fixture.Emit(ValueOpcode::ReadFirstLane, {Value(1u), mask}), accepted});
    };
    for (size_t index = 0; index < clean.size(); index += 20) {
      add(clean[index], true);
      add(floating[index], false);
    }
    add(after, false);
    if (reversed) std::ranges::reverse(queries);
    RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
    for (uint32_t round = 0; round < 2; round++) {
      for (const auto &query : queries) {
        Check(reused.Validate(query.value) == query.accepted &&
                  ValidateRuntimeValue(fixture.program, query.value,
                                       RuntimeValueType::Integer) ==
                      query.accepted,
              "a loop's dependencies were classified wrongly");
      }
    }
  }

  {
    // A float rejects the mask before its SRT value is needed. Validating that value would
    // overflow a stack of the usual size. Nor may its state reach its sibling.
    Fixture fixture;
    auto deep = fixture.Emit(ValueOpcode::GetUserData,
                             {Value(static_cast<ScalarReg>(2))});
    for (uint32_t index = 0; index < 200000; index++) {
      deep = fixture.Emit(ValueOpcode::IAdd32, {deep, Value(1u)});
    }
    fixture.program.srt_reads = {{deep, 0}};
    const auto read = fixture.Emit(
        ValueOpcode::ReadConst,
        {fixture.Emit(ValueOpcode::GetSrtResource), Value(0u)});
    const auto bad =
        fixture.Emit(ValueOpcode::BitCastU32F32, {Value::F32(1.f)});
    const auto lane = fixture.Emit(ValueOpcode::LaneId);
    const auto query = [&](Value left, Value right) {
      return fixture.Emit(
          ValueOpcode::ReadFirstLane,
          {Value(1u), fixture.Emit(ValueOpcode::IEqual32, {left, right})});
    };
    const auto rejected = query(bad, read);
    const auto sibling = query(lane, Value(0u));
    RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
    Check(reused.Validate(Value(7u)) && !reused.Validate(rejected) &&
              reused.Validate(sibling) && !reused.Validate(rejected),
          "classifying a mask needed its SRT value or changed its sibling");
  }

  {
    // Two reads of one slot whose value's mask leads back to the first of them: the proof of the
    // mask made under the first read is used again under the second.
    Fixture fixture;
    const auto resource = fixture.Emit(ValueOpcode::GetSrtResource);
    const auto first = fixture.Emit(ValueOpcode::ReadConst, {resource, Value(0u)});
    const auto second = fixture.Emit(ValueOpcode::ReadConst, {resource, Value(0u)});
    const auto mask = fixture.Emit(ValueOpcode::IEqual32, {first, Value(0u)});
    fixture.program.srt_reads = {
        {fixture.Emit(ValueOpcode::ReadFirstLane, {Value(1u), mask}), 0}};
    const auto both = fixture.Emit(ValueOpcode::IAdd32, {first, second});
    RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
    Check(reused.Validate(Value(7u)) && reused.Validate(both) &&
              reused.Validate(both) &&
              ValidateRuntimeValue(fixture.program, both, RuntimeValueType::Integer),
          "reads of one cyclic SRT value changed their result");
  }

  {
    // The same kind of reuse, where a fresh walk of the dependency would reject.
    Fixture fixture;
    const auto active = fixture.Emit(
        ValueOpcode::IEqual32, {fixture.Emit(ValueOpcode::LaneId), Value(0u)});
    const auto read = fixture.Emit(
        ValueOpcode::ReadConst,
        {fixture.Emit(ValueOpcode::GetSrtResource), Value(0u)});
    const auto next = fixture.Emit(ValueOpcode::IAdd32, {read, Value(0u)});
    const auto selected =
        fixture.Emit(ValueOpcode::SelectU32, {active, Value(1u), next});
    const auto first =
        fixture.Emit(ValueOpcode::ReadFirstLane, {selected, active});
    fixture.program.srt_reads = {{first, 0}};
    const auto both = fixture.Emit(ValueOpcode::IAdd32, {read, first});
    Check(ValidateRuntimeValue(fixture.program, both, RuntimeValueType::Integer),
          "a cyclic SRT value was rejected");
    RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
    for (uint32_t round = 0; round < 8; round++) {
      Check(reused.Validate(both),
            "a cyclic SRT value's result changed between runs");
    }
  }

  // A loop that reads an SRT value whose result is settled by an earlier run, or only by a later
  // one. Enough queries follow for its values to be classified again.
  for (const bool valid : {true, false}) {
    for (const bool settled_first : {true, false}) {
      Fixture fixture;
      const auto lane = fixture.Emit(ValueOpcode::LaneId);
      const auto source =
          valid ? fixture.Emit(ValueOpcode::GetUserData,
                               {Value(static_cast<ScalarReg>(2))})
                : lane;
      fixture.program.user_data_count = 1;
      fixture.program.srt_reads = {{source, 0}};
      const auto read = fixture.Emit(
          ValueOpcode::ReadConst,
          {fixture.Emit(ValueOpcode::GetSrtResource), Value(0u)});
      auto &phi = fixture.BlockAt().AppendNewInst(ValueOpcode::Phi);
      phi.SetFlags(Type::U32);
      phi.AddPhiOperand(&fixture.BlockAt(), lane);
      std::vector<Value> body{Value(&phi)};
      for (uint32_t index = 0; index < 20; index++) {
        body.push_back(fixture.Emit(
            ValueOpcode::IAdd32,
            {body.back(), index == 10 ? read : Value(index)}));
      }
      phi.AddPhiOperand(&fixture.BlockAt(), body.back());
      RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
      Check(reused.Validate(settled_first ? source : Value(7u)) ==
                (valid || !settled_first),
            "the SRT value's own result is wrong");
      std::vector<Value> queries;
      for (const auto value : body) {
        queries.push_back(fixture.Emit(
            ValueOpcode::ReadFirstLane,
            {Value(1u),
             fixture.Emit(ValueOpcode::IEqual32, {value, Value(0u)})}));
      }
      for (uint32_t round = 0; round < 8; round++) {
        for (const auto query : queries) {
          Check(reused.Validate(query) == valid &&
                    ValidateRuntimeValue(fixture.program, query,
                                         RuntimeValueType::Integer) == valid,
                "a loop did not follow the result of its SRT value");
        }
      }
    }
  }

  // A float rejects the mask before its alias, which has no operand, is needed. The alias is the
  // other operand, the SRT value or the slot of a read.
  for (uint32_t place = 0; place < 3; place++) {
    Fixture fixture;
    const auto alias = fixture.Emit(ValueOpcode::Identity, {Value(0u)});
    const auto bad =
        fixture.Emit(ValueOpcode::BitCastU32F32, {Value::F32(1.f)});
    auto other = alias;
    if (place != 0) {
      fixture.program.srt_reads = {{place == 1 ? alias : Value(1u), 0}};
      other = fixture.Emit(ValueOpcode::ReadConst,
                           {fixture.Emit(ValueOpcode::GetSrtResource),
                            place == 2 ? alias : Value(0u)});
    }
    const auto query = fixture.Emit(
        ValueOpcode::ReadFirstLane,
        {Value(1u), fixture.Emit(ValueOpcode::IEqual32, {bad, other})});
    alias.Instruction()->DropArgs();
    RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
    Check(reused.Validate(Value(7u)) && !reused.Validate(query) &&
              !reused.Validate(query),
          "classifying a mask needed an alias without an operand");
  }

  // The same for a null instruction, directly and behind as many aliases as are followed.
  for (const uint32_t aliases : {0u, 1u, 16u}) {
    Fixture fixture;
    const auto bad =
        fixture.Emit(ValueOpcode::BitCastU32F32, {Value::F32(1.f)});
    auto other = Value(0u);
    Inst *last = nullptr;
    for (uint32_t index = 0; index < aliases; index++) {
      other = fixture.Emit(ValueOpcode::Identity, {other});
      if (index == 0) last = other.Instruction();
    }
    const auto mask = fixture.Emit(ValueOpcode::IEqual32, {bad, other});
    const auto query =
        fixture.Emit(ValueOpcode::ReadFirstLane, {Value(1u), mask});
    const Value null(static_cast<Inst *>(nullptr));
    if (last != nullptr) {
      last->SetArg(0, null);
    } else {
      mask.Instruction()->SetArg(1, null);
    }
    RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
    Check(reused.Validate(Value(7u)) && !reused.Validate(query) &&
              !reused.Validate(query),
          "classifying a mask needed a null instruction");
  }

  {
    // Once a value is known to be rejected, its user's other operand is skipped. That operand can
    // still be classified by a later query.
    Fixture fixture;
    const auto bad =
        fixture.Emit(ValueOpcode::BitCastU32F32, {Value::F32(1.f)});
    const auto lane = fixture.Emit(ValueOpcode::LaneId);
    const auto skipped = fixture.Emit(ValueOpcode::IAdd32, {lane, Value(1u)});
    const auto query = [&](Value left, Value right) {
      return fixture.Emit(
          ValueOpcode::ReadFirstLane,
          {Value(1u), fixture.Emit(ValueOpcode::IEqual32, {left, right})});
    };
    const auto first = query(bad, Value(0u));
    const auto both = query(bad, skipped);
    const auto alone = query(skipped, Value(0u));
    RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
    Check(reused.Validate(Value(7u)) && !reused.Validate(first) &&
              !reused.Validate(both) && reused.Validate(alone) &&
              !reused.Validate(both),
          "a skipped operand was classified wrongly");
  }

  // Chains of aliases around the length that classification follows, as an operand and as an SRT
  // value. Longer ones are left to the visits, with the same results.
  for (const uint32_t aliases : {0u, 1u, 15u, 16u, 17u, 100u}) {
    for (const bool valid : {true, false}) {
      for (const bool in_srt : {false, true}) {
        Fixture fixture;
        auto value =
            valid ? fixture.Emit(ValueOpcode::GetUserData,
                                 {Value(static_cast<ScalarReg>(2))})
                  : fixture.Emit(ValueOpcode::BitCastU32F32, {Value::F32(1.f)});
        for (uint32_t index = 0; index < aliases; index++) {
          value = fixture.Emit(ValueOpcode::Identity, {value});
        }
        if (in_srt) {
          fixture.program.srt_reads = {{value, 0}};
          value = fixture.Emit(
              ValueOpcode::ReadConst,
              {fixture.Emit(ValueOpcode::GetSrtResource), Value(0u)});
        }
        const auto query = fixture.Emit(
            ValueOpcode::ReadFirstLane,
            {Value(1u),
             fixture.Emit(ValueOpcode::IEqual32, {value, Value(0u)})});
        RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
        Check(reused.Validate(Value(7u)), "an immediate was rejected");
        for (uint32_t round = 0; round < 8; round++) {
          Check(reused.Validate(query) == valid &&
                    ValidateRuntimeValue(fixture.program, query,
                                         RuntimeValueType::Integer) == valid,
                "a chain of aliases changed its value's result");
        }
      }
    }
  }

  {
    // Both immutable modes reject SRT reads, but only one rejects address reads.
    Fixture fixture;
    fixture.program.srt_reads = {{Value(1u), 0}};
    const auto read = fixture.Emit(
        ValueOpcode::ReadConst,
        {fixture.Emit(ValueOpcode::GetSrtResource), Value(0u)});
    const auto load =
        RawRead(fixture, Address(fixture, Value(0x1000u), Value(0u)), Value(0u),
                fixture.AddMemory(ResourceKind::ScalarAddress));
    const auto query = [&](Value value) {
      return fixture.Emit(
          ValueOpcode::ReadFirstLane,
          {Value(1u), fixture.Emit(ValueOpcode::IEqual32, {value, Value(0u)})});
    };
    const auto on_read = query(read), on_load = query(load);
    for (const auto type :
         {RuntimeValueType::Any, RuntimeValueType::Integer,
          RuntimeValueType::ImmutableInteger,
          RuntimeValueType::StorageImmutableInteger}) {
      const bool mutable_type =
          type == RuntimeValueType::Any || type == RuntimeValueType::Integer;
      RuntimeValueValidator reused(fixture.program, type);
      for (uint32_t round = 0; round < 3; round++) {
        Check(reused.Validate(on_read) == mutable_type &&
                  reused.Validate(on_load) ==
                      (type != RuntimeValueType::ImmutableInteger),
              "a reused validator ignored its type's rules for reads");
      }
    }
  }

  // An SRT read without a value has nothing to accept.
  Fixture fixture;
  fixture.program.srt_reads = {{Value{}, 0}};
  const auto read = fixture.Emit(
      ValueOpcode::ReadConst,
      {fixture.Emit(ValueOpcode::GetSrtResource), Value(0u)});
  const auto mask = fixture.Emit(ValueOpcode::IEqual32, {read, Value(0u)});
  const auto first = fixture.Emit(ValueOpcode::ReadFirstLane, {Value(1u), mask});
  RuntimeValueValidator reused(fixture.program, RuntimeValueType::Integer);
  Check(!reused.Validate(first) && !reused.Validate(first),
        "an SRT read without a value was accepted");
}

void TestConstantBufferBounds() {
  struct Case {
    uint32_t offset;
    uint32_t immediate;
    uint32_t stride;
    uint32_t records;
    uint32_t expected;
    uint32_t reads;
  };
  struct MemoryProbe {
    TestMemory memory{{{0x3000u, 0x12345678u}, {0x300cu, 0xa5a5a5a5u}}};
    uint32_t attempts = 0;
  };
  const auto read_memory = [](void *userdata, uint64_t address,
                              std::span<uint32_t> values) {
    auto &probe = *static_cast<MemoryProbe *>(userdata);
    ++probe.attempts;
    return ReadMemory(&probe.memory, address, values);
  };
  // PS5 scalar-buffer loads return zero per out-of-range DWORD without an access;
  // an unreadable in-range address is accessed and reads as zero too.
  for (const auto &test : {Case{12u, 0u, 0u, 16u, 0xa5a5a5a5u, 1u},
                           Case{3u, 1u, 0u, 16u, 0x12345678u, 1u},
                           Case{0xfffffffcu, 4u, 0u, 16u, 0u, 0u},
                           Case{16u, 0u, 0u, 16u, 0u, 0u},
                           Case{12u, 0u, 0u, 14u, 0u, 0u},
                           Case{0u, 0u, 0u, 0u, 0u, 0u},
                           Case{8u, 0u, 0u, 16u, 0u, 1u},
                           Case{12u, 0u, 48u, 32768u, 0xa5a5a5a5u, 1u},
                           Case{0x6339c0u, 16u, 48u, 32768u, 0u, 0u}}) {
    Fixture fixture;
    const auto memory = fixture.AddMemory(ResourceKind::ScalarBuffer, test.immediate);
    const auto buffer =
        fixture.Emit(ValueOpcode::GetBufferResource,
                     {Value(0x3000u), Value(test.stride << 16u),
                      Value(test.records), Value(0u)});
    const auto read = fixture.EmitMemory(ValueOpcode::ReadConstBuffer,
                                         {buffer, Value(test.offset)}, memory);
    LoadBuffer(fixture, {read, Value(0u), Value(16u), Value(0u)});
    fixture.Plan();

    MemoryProbe memory_image;
    FakeGuestMemory fake(read_memory, &memory_image);
    std::vector<uint32_t> flat;
    Check(WalkSrt(ExtractResourcePlan(fixture.program), {}, flat, nullptr),
          "constant-buffer walk misaligned or wrapped its offset components");
    Check(flat == std::vector<uint32_t>{test.expected} && memory_image.attempts == test.reads,
          "constant-buffer walk read the wrong word or accessed an out-of-bounds address");
  }
}

void TestReadLaneElimination() {
  Fixture fixture;
  const auto undef = fixture.Emit(ValueOpcode::UndefU32);
  const auto write = fixture.Emit(ValueOpcode::WriteLane,
                                  {undef, Value(0xdeadbeefu), Value(5u)});
  const auto read = fixture.Emit(ValueOpcode::ReadLane, {write, Value(5u)});
  const auto use = fixture.Emit(ValueOpcode::IAdd32, {read, Value(1u)});
  const auto stats = EliminateReadLane(fixture.program, 64);
  Check(stats.rewritten_reads == 1 &&
            use.ResolveInstruction()->Arg(0).Resolve() == Value(0xdeadbeefu),
        "fixed-lane typed read was not rewritten from its SSA write chain");

  const auto selector = fixture.Emit(ValueOpcode::GetUserData,
                                     {Value(static_cast<ScalarReg>(2))});
  const auto dynamic = fixture.Emit(ValueOpcode::ReadLane, {write, selector});
  fixture.Emit(ValueOpcode::IAdd32, {dynamic, Value(1u)});
  Check(EliminateReadLane(fixture.program, 64).rewritten_reads == 0,
        "dynamic-lane read was rewritten unsafely");
}

void TestCompleteWaveReduction() {
  enum class Case {
    Masked, ScalarExec, Wave32, Wave32Rows, Wave32Maximum, RowMask, BankMask,
    Shift, FetchInactive, BoundControl, Dpp8, MoveExec, UpdateExec,
    Previous, DppSource, CrossExec, CrossRow, CrossSelectorLow,
    CrossSelectorHigh, CrossFetch, CrossBound, CrossSource, FinalExec,
    Endpoint, EndpointSource, CrossBlock, WrongOperation, MixedJoin, MixedRows,
    Or, Add, SignedMin, SignedMax, And, Xor
  };
  for (const auto test : {Case::Masked, Case::ScalarExec, Case::Wave32,
       Case::Wave32Rows, Case::Wave32Maximum, Case::RowMask, Case::BankMask,
       Case::Shift, Case::FetchInactive, Case::BoundControl, Case::Dpp8,
       Case::MoveExec, Case::UpdateExec, Case::Previous, Case::DppSource,
       Case::CrossExec, Case::CrossRow, Case::CrossSelectorLow,
       Case::CrossSelectorHigh, Case::CrossFetch, Case::CrossBound,
       Case::CrossSource, Case::FinalExec, Case::Endpoint, Case::EndpointSource,
       Case::CrossBlock, Case::WrongOperation, Case::MixedJoin, Case::MixedRows,
       Case::Or, Case::Add, Case::SignedMin, Case::SignedMax, Case::And, Case::Xor}) {
    Fixture fixture(test == Case::CrossBlock ? 2 : 1);
    const auto source = fixture.Emit(ValueOpcode::LaneId);
    const auto mask = fixture.Emit(ValueOpcode::ULessThan32, {source, Value(19u)});
    const auto negated = fixture.Emit(ValueOpcode::LogicalNot, {mask});
    auto enabled = fixture.Emit(ValueOpcode::LogicalOr, {negated, mask});
    if (test == Case::ScalarExec) {
      // s_orn2_saveexec of a mask that is not a ballot, read back as a lane bit.
      const auto exec = fixture.Emit(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(2))});
      const auto full = fixture.Emit(ValueOpcode::BitwiseOr32,
          {fixture.Emit(ValueOpcode::BitwiseNot32, {exec}), exec});
      const auto bit = fixture.Emit(ValueOpcode::BitwiseAnd32, {source, Value(31u)});
      const auto shifted = fixture.Emit(ValueOpcode::ShiftRightLogical32, {full, bit});
      enabled = fixture.Emit(ValueOpcode::INotEqual32,
          {fixture.Emit(ValueOpcode::BitwiseAnd32, {shifted, Value(1u)}), Value(0u)});
    }
    // Scans seed lanes outside EXEC with their operation's identity.
    const auto [operation, neutral] = [&]() -> std::pair<ValueOpcode, uint32_t> {
      switch (test) {
        case Case::Wave32Maximum: return {ValueOpcode::UMax32, 0u};
        case Case::Or: return {ValueOpcode::BitwiseOr32, 0u};
        case Case::Add: return {ValueOpcode::IAdd32, 0u};
        case Case::SignedMin: return {ValueOpcode::SMin32, INT32_MAX};
        case Case::SignedMax: return {ValueOpcode::SMax32, 0x80000000u};
        case Case::And: return {ValueOpcode::BitwiseAnd32, UINT32_MAX};
        case Case::Xor: return {ValueOpcode::BitwiseXor32, 0u};
        case Case::WrongOperation: return {ValueOpcode::ISub32, UINT32_MAX};
        default: return {ValueOpcode::UMin32, UINT32_MAX};
      }
    }();
    // Mixed cases scan rows with UMin but join the rows (MixedRows) or only combine the
    // endpoints (MixedJoin) with IAdd.
    const auto join = test == Case::MixedRows ? ValueOpcode::IAdd32 : operation;
    const auto last = test == Case::MixedJoin ? ValueOpcode::IAdd32 : join;
    const auto seed = fixture.Emit(ValueOpcode::SelectU32, {mask, source, Value(neutral)});
    auto prefix = fixture.Emit(ValueOpcode::SelectU32, {enabled, seed, source});
    Value preserved;
    for (const uint32_t shift : {1u, 2u, 4u, 8u}) {
      DppMoveFlags flags{.control = 0x110u + shift};
      if (shift == 2) {
        if (test == Case::RowMask) flags.row_mask = 7;
        if (test == Case::BankMask) flags.bank_mask = 7;
        if (test == Case::Shift) flags.control = 0x113;
        if (test == Case::FetchInactive) flags.fetch_inactive = true;
        if (test == Case::BoundControl) flags.bound_control = true;
        if (test == Case::Dpp8) flags.dpp8 = true;
      }
      const auto move = fixture.Emit(ValueOpcode::DppMoveU32,
          {test == Case::DppSource ? source : prefix, test == Case::MoveExec ? mask : enabled});
      move.Instruction()->SetFlags(flags);
      const auto combined = fixture.Emit(operation, {move, prefix});
      const auto update = fixture.Emit(ValueOpcode::DppUpdateU32,
          {combined, test == Case::Previous ? source : prefix,
           test == Case::UpdateExec ? mask : enabled});
      update.Instruction()->SetFlags(flags);
      prefix = update;
      if (shift == 2) preserved = fixture.Emit(ValueOpcode::ReferenceU32, {prefix});
    }
    const auto cross_exec = test == Case::CrossExec ? mask : enabled;
    const auto cross = fixture.Emit(ValueOpcode::Permlane16U32,
        {test == Case::CrossSource ? source : prefix,
         Value(test == Case::CrossSelectorLow ? 0xfffffff0u : UINT32_MAX),
         Value(test == Case::CrossSelectorHigh ? 0xfffffff0u : UINT32_MAX), cross_exec,
         Value(0u)});
    cross.Instruction()->SetFlags(PermlaneFlags{
        .x16 = test != Case::CrossRow, .fetch_inactive = test == Case::CrossFetch,
        .bound_control = test != Case::CrossBound});
    const auto cross_write = fixture.Emit(ValueOpcode::SelectU32, {enabled, cross, source});
    const auto combined = fixture.Emit(join, {prefix, cross_write});
    const auto final = fixture.Emit(ValueOpcode::SelectU32,
        {test == Case::FinalExec ? mask : enabled, combined, prefix});
    const uint32_t result_block = test == Case::CrossBlock ? 1u : 0u;
    // Wave32 reads each half's row endpoint from the scan itself.
    const bool rows = test == Case::Wave32Rows || test == Case::ScalarExec ||
                      test == Case::Wave32Maximum;
    const auto endpoints = rows ? prefix : final;
    uint32_t low_lane = test == Case::Endpoint ? 30u : 31u;
    if (rows) low_lane = 15u;
    const auto low = fixture.Emit(ValueOpcode::ReadLane,
        {endpoints, Value(low_lane)}, 0, result_block);
    const auto high = fixture.Emit(ValueOpcode::ReadLane,
        {test == Case::EndpointSource ? prefix : endpoints, Value(rows ? 31u : 63u)}, 0,
        result_block);
    const auto result = fixture.Emit(last, {high, low}, 0, result_block);
    const auto use = fixture.Emit(ValueOpcode::ReferenceU32, {result}, 0, result_block);
    using Terminator = Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
    fixture.BlockAt(result_block).terminator.kind = Terminator::Return;
    if (result_block != 0) {
      fixture.BlockAt().AddBranch(&fixture.BlockAt(1));
      fixture.BlockAt().terminator.kind = Terminator::Branch;
      fixture.BlockAt().terminator.true_block = &fixture.BlockAt(1);
    }
    ValidateProgram(fixture.program);
    // The pipeline folds full-EXEC predicates to true before eliminating reads.
    const uint32_t wave_size = test == Case::Wave32 || rows ? 32u : 64u;
    ConstantPropagationPass(fixture.program.blocks, wave_size);
    const auto stats = EliminateReadLane(fixture.program, wave_size);
    // Each case that sets an operation other than UMin, except WrongOperation, matches.
    const bool matches = test == Case::Masked || rows ||
                         (operation != ValueOpcode::UMin32 && test != Case::WrongOperation);
    Check(stats.rewritten_reductions == (matches ? 1u : 0u) && stats.rewritten_reads == 0,
          ("wave reduction proof failed case " + std::to_string(static_cast<unsigned>(test))).c_str());
    if (matches) {
      const auto *reduction = use.Instruction()->Arg(0).ResolveInstruction();
      Check(reduction->GetOpcode() == ValueOpcode::SubgroupReduceU32 &&
                reduction->Flags<ValueOpcode>() == operation &&
                reduction->Arg(0).Resolve() == seed.Resolve(),
            "wave reduction changed the neutral-masked input");
      RemoveIdentities(fixture.program);
      EliminateDeadCode(fixture.program.blocks);
      uint32_t updates = 0;
      for (const auto &inst : fixture.BlockAt()) {
        updates += inst.GetOpcode() == ValueOpcode::DppUpdateU32;
        Check(inst.GetOpcode() != ValueOpcode::ReadLane &&
                  inst.GetOpcode() != ValueOpcode::Permlane16U32,
              "wave reduction retained unused endpoint or cross-row operations");
      }
      Check(updates == 2 && preserved.Instruction()->Arg(0).Instruction()->HasUses(),
            "wave reduction destroyed an independently consumed prefix or kept its dead suffix");
      ValidateProgram(fixture.program);
    } else {
      Check(use.Instruction()->Arg(0).Resolve() == result,
            "rejected wave reduction proof changed its original result");
    }
  }
}

void TestSignedMinDescriptorInputs() {
  Fixture fixture;
  const auto user = fixture.Emit(ValueOpcode::GetUserData,
                                 {Value(static_cast<ScalarReg>(2))});
  const auto low = fixture.Emit(ValueOpcode::SMin32, {user, Value(2u)});
  fixture.program.descriptor_sources.push_back(
      {.dwords = {low}, .dword_count = 1});

  auto plan = ExtractResourcePlan(fixture.program);
  for (const auto [input, expected] :
       std::array<std::pair<uint32_t, uint32_t>, 2>{
           {{7u, 2u}, {0xfffffffdu, 0xfffffffdu}}}) {
    const std::array user_data{input};
    DescriptorValue result;
    Check(EvaluateSource(plan, {.user_data = user_data}, 0, result) &&
              result.dwords[0] == expected,
          "descriptor signed minimum compared unsigned");
  }
}

void TestOptimizationPipeline() {
  Fixture fixture;
  const auto sum = fixture.Emit(ValueOpcode::IAdd32, {Value(40u), Value(2u)});
  const auto kept = fixture.Emit(ValueOpcode::BitwiseOr32, {sum, Value(0u)});
  fixture.Emit(ValueOpcode::ReferenceU32, {kept});
  fixture.Emit(ValueOpcode::IMul32, {Value(6u), Value(7u)});

  ConstantPropagationPass(fixture.program.blocks);
  RemoveIdentities(fixture.program);
  EliminateDeadCode(fixture.program.blocks);

  const auto &instructions = fixture.BlockAt().Instructions();
  Check(instructions.size() == 1 &&
            instructions.front().GetOpcode() == ValueOpcode::ReferenceU32 &&
            instructions.front().Arg(0).Resolve() == Value(42u),
        "typed constant propagation, identity folding, or dead-code "
        "elimination regressed");
}

void TestControlFlowValueSurvivesReadLaneFolding() {
  Fixture fixture(3);
  auto *entry = fixture.program.blocks[0];
  auto *taken = fixture.program.blocks[1];
  auto *other = fixture.program.blocks[2];
  entry->AddBranch(taken);
  entry->AddBranch(other);

  auto &entry_info = *fixture.program.blocks[0];
  entry_info.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::ConditionalBranch;
  entry_info.terminator.true_block = taken;
  entry_info.terminator.false_block = other;
  fixture.program.blocks[1]->terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
  fixture.program.blocks[2]->terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;

  const auto undef = fixture.Emit(ValueOpcode::UndefU32);
  const auto write =
      fixture.Emit(ValueOpcode::WriteLane, {undef, Value(42u), Value(5u)});
  const auto read = fixture.Emit(ValueOpcode::ReadLane, {write, Value(5u)});
  entry_info.condition =
      fixture.Emit(ValueOpcode::IEqual32, {read, Value(42u)});
  fixture.Emit(ValueOpcode::Reference, {entry_info.condition});

  Check(EliminateReadLane(fixture.program, 64).rewritten_reads == 1,
        "control-flow fixture did not eliminate its fixed-lane read");
  ConstantPropagationPass(fixture.program.blocks);
  RemoveIdentities(fixture.program);
  EliminateDeadCode(fixture.program.blocks);

  Check(entry_info.condition == Value(true),
        "folded branch condition did not survive identity removal");
  ValidateProgram(fixture.program);
}

void TestDeadPhiCyclesAndPlanningRoots() {
  Fixture fixture(2);
  auto &entry = fixture.BlockAt(0);
  auto &loop = fixture.BlockAt(1);
  entry.AddBranch(&loop);
  loop.AddBranch(&loop);
  const auto source = fixture.Emit(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(2))});
  const auto identity = fixture.Emit(ValueOpcode::Identity, {source});
  auto &live = loop.AppendNewInst(ValueOpcode::Phi, {}, uint64_t(Type::U32));
  live.AddPhiOperand(&entry, identity);
  live.AddPhiOperand(&loop, Value(&live));
  const auto reference = fixture.Emit(ValueOpcode::ReferenceU32, {Value(&live)}, 0, 1);
  auto &dead = loop.AppendNewInst(ValueOpcode::Phi, {}, uint64_t(Type::U32));
  const auto increment = fixture.Emit(ValueOpcode::IAdd32, {Value(&dead), Value(1u)}, 0, 1);
  dead.AddPhiOperand(&entry, source);
  dead.AddPhiOperand(&loop, increment);
  const auto retained = fixture.Emit(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(3))});
  auto &planning = fixture.program.value_storage.emplace_back(ValueOpcode::Identity);
  planning.SetArg(0, retained);

  EliminateDeadCode(fixture.program.blocks);
  Check(entry.Instructions().size() == 3 && loop.Instructions().size() == 2,
        "dead Phi cycle survived or a live/planning dependency was removed");
  Check(identity.Instruction()->Arg(0) == source && live.Arg(0) == identity &&
            live.Arg(1) == Value(&live) && planning.Arg(0) == retained,
        "DCE did not preserve direct Identity operands or live Phi recurrence");
  // Dropping roots must clear prior marks and remove the newly dead SCC safely.
  reference.Instruction()->Invalidate();
  planning.Invalidate();
  EliminateDeadCode(fixture.program.blocks);
  Check(entry.empty() && loop.empty(), "DCE reused stale marks after removing its roots");
}

void TestUndefinedRuntimeValueFails() {
  Fixture fixture;
  const auto undef = fixture.Emit(ValueOpcode::UndefU32);

  fixture.program.descriptor_sources.push_back(
      {.dwords = {undef}, .dword_count = 1});
  auto plan = ExtractResourcePlan(fixture.program);
  DescriptorValue result;
  Check(!EvaluateSource(plan, {}, 0, result),
        "undefined typed descriptor source was accepted");
}

} // namespace

namespace Common {

void DbgExitIfHandler(const char *, const char *, int) { std::abort(); }

void DbgExitHandler(const char *, int, std::string_view text) {
  throw std::runtime_error(std::string(text));
}

} // namespace Common

int main() {
  try {
    TestImmediateFlatteningAndGvn();
    TestRawScalarComponentAlignment();
    TestScalarMemoryDomainMismatchFails();
    TestDynamicReadRemainsTyped();
    TestNestedSrtWalk();
    TestShaderBaseAndUserData();
    TestCarryAndBitFields();
    TestInvariantAndDivergentPhi();
    TestOperandMutationLifecycle();
    TestReplacementKeepsUseOrder();
    TestControlDependentStandaloneLoadStaysTyped();
    TestRuntime64BitDescriptorOps();
    TestUniformFirstLaneSamplerLod();
    TestFloatComparisonDescriptorInputs();
    TestSignedConversionDescriptorInputs();
    TestSignedMinDescriptorInputs();
    TestSharedIntegerRuntimeDependencies();
    TestSharedMaskedRuntimeValues();
    TestReusedCyclicRuntimeValues();
    TestReusedRuntimeValidator();
    TestClassifiedLoopDependencies();
    TestConstantBufferBounds();
    TestReadLaneElimination();
    TestCompleteWaveReduction();
    TestOptimizationPipeline();
    TestControlFlowValueSurvivesReadLaneFolding();
    TestDeadPhiCyclesAndPlanningRoots();
    TestUndefinedRuntimeValueFails();
    std::cout << "TypedValuePlanningTests: all cases passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "TypedValuePlanningTests: failed: " << e.what() << '\n';
    return 1;
  }
}

// Keep this focused standalone target self-contained by amalgamating its small
// typed-IR implementation set.
#include "../src/graphics/shader/recompiler/ir/Block.cpp"
#include "../src/graphics/shader/recompiler/ir/Program.cpp"
#include "../src/graphics/shader/recompiler/ir/Type.cpp"
#include "../src/graphics/shader/recompiler/ir/Value.cpp"
#include "../src/graphics/shader/recompiler/ir/passes/ResourceTracking.cpp"
#include "../src/graphics/shader/recompiler/ir/opcodes/ValueOpcodes.cpp"
#include "../src/graphics/shader/recompiler/ir/passes/ConstantPropagation.cpp"
#include "../src/graphics/shader/recompiler/ir/passes/DeadCodeElimination.cpp"
