// VGPU_ASYNC_LAUNCH=late: a kernel does not start until something needs it, so a host that reads what it writes without
// synchronising reads the old value. On a card these reads are a race the host usually loses; here it always does.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what) {
  std::printf("%-4s %s\n", ok ? "ok" : "FAIL", what);
  std::fflush(stdout);
  if (!ok) ++failures;
}

__global__ void put(unsigned* p, unsigned v) { *p = v; }
__global__ void poke_null(int* p) { *p = 7; }

int main() {
  unsigned *d = nullptr, *pinned = nullptr;
  cudaMalloc(&d, 4);
  cudaMallocHost(&pinned, 4);
  volatile unsigned* seen = pinned;
  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);

  // A missing cudaDeviceSynchronize after a launch on the default stream.
  *pinned = 0;
  put<<<1, 1>>>(pinned, 1u);
  check(*seen == 0, "default stream: the host reads the old value before it synchronises");
  check(cudaDeviceSynchronize() == cudaSuccess && *seen == 1, "cudaDeviceSynchronize: the new value");

  // A missing cudaStreamSynchronize after a launch and an asynchronous copy.
  *pinned = 0;
  put<<<1, 1, 0, s>>>(d, 2u);
  cudaMemcpyAsync(pinned, d, 4, cudaMemcpyDeviceToHost, s);
  check(*seen == 0, "a copy behind a held kernel has not happened either");
  check(cudaStreamSynchronize(s) == cudaSuccess && *seen == 2, "cudaStreamSynchronize: the copy is there");

  // A blocking copy comes after the kernel without a synchronize, as on a card.
  put<<<1, 1>>>(d, 3u);
  unsigned host = 0;
  cudaMemcpy(&host, d, 4, cudaMemcpyDeviceToHost);
  check(host == 3, "cudaMemcpy after a launch sees its result");

  // Queries say not ready, and polling them ends.
  cudaEvent_t e;
  cudaEventCreate(&e);
  put<<<1, 1, 0, s>>>(pinned, 4u);
  cudaEventRecord(e, s);
  check(cudaEventQuery(e) == cudaErrorNotReady, "cudaEventQuery behind a held kernel is cudaErrorNotReady");
  while (cudaEventQuery(e) == cudaErrorNotReady) {
  }
  check(*seen == 4, "polling the event ends with the kernel run");
  put<<<1, 1>>>(pinned, 5u);
  while (cudaStreamQuery(0) == cudaErrorNotReady) {
  }
  check(*seen == 5, "polling the default stream ends with the kernel run");

  // A host that spins on the kernel's store with no call in the loop is not left hanging.
  put<<<1, 1>>>(pinned, 6u);
  while (*seen != 6) {
  }
  check(true, "a held kernel starts by itself in the end");

  // A driver call follows the held kernel.
  put<<<1, 1>>>(pinned, 7u);
  check(cuCtxSynchronize() == CUDA_SUCCESS && *seen == 7, "cuCtxSynchronize runs the held kernel");

  // A kernel's fault surfaces at a later call, not at the launch.
  cudaFreeHost(pinned);
  cudaFree(d);
  poke_null<<<1, 1>>>(nullptr);
  check(cudaGetLastError() == cudaSuccess, "right after the launch of a faulting kernel the last error is clean");
  check(cudaDeviceSynchronize() == cudaErrorIllegalAddress, "the synchronize reports the illegal address");

  std::printf(failures ? "FAILED: %d check(s)\n" : "all checks passed\n", failures);
  return failures ? 1 : 0;
}
