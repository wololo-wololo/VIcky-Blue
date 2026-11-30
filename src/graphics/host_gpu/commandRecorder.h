#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_COMMANDRECORDER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_COMMANDRECORDER_H_

#include <mutex>

namespace Libs::Graphics::CommandRecorder {

// The Vulkan commands, the descriptor updates and the queue submits of the GPU thread run on a thread of their
// own, in the same order; the GPU thread only copies the arguments. KYTY_RECORD_THREAD=0: off (direct calls).
// After the dispatcher has the device functions.
void Install();
// The calling thread's commands go to the recorder thread from now on.
void BindThread();
// Returns when the recorder thread ran all published commands (and all of this thread's). Before a library that
// records with its own functions.
void Drain();
// The same, and the queues stay free until the lock ends. For a library that submits with its own functions.
[[nodiscard]] std::unique_lock<std::mutex> LockQueue();

} // namespace Libs::Graphics::CommandRecorder

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_COMMANDRECORDER_H_
