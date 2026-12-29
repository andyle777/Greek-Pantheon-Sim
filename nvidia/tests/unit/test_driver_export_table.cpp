// What the driver says when a CUDA runtime that is not VirtualGPU's asks it for an export table, NVIDIA's undocumented
// interface. The usual reason is a program that links the runtime statically; but a program that asks for the
// libcudart.so.N of another CUDA major version than VirtualGPU was built with gets NVIDIA's shared one, and telling
// that one to rebuild with -cudart shared is wrong. The stand-in here is an empty library of that name.
#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "vtest.hpp"

VTEST(a_shared_runtime_of_another_version_is_named) {
  setenv("VGPU_QUIET", "0", 1);
  void* runtime = dlopen(FAKE_CUDART, RTLD_NOW);
  VCHECK(runtime != nullptr);
  std::FILE* file = std::tmpfile();
  VCHECK(file != nullptr);
  const int saved = dup(2);
  dup2(fileno(file), 2);
  const unsigned char uuid[16] = {1, 2, 3};   // no table has this name
  const void* table = &uuid;
  (void)cuGetExportTable(&table, reinterpret_cast<const CUuuid*>(uuid));
  std::fflush(stderr);
  dup2(saved, 2);
  close(saved);
  std::rewind(file);
  std::string said(4096, '\0');
  said.resize(std::fread(said.data(), 1, said.size(), file));
  std::fclose(file);
  VCHECK_CONTAINS(said, FAKE_CUDART);
  VCHECK_CONTAINS(said, "major version");
  VCHECK(said.find("-cudart shared") == std::string::npos);
  dlclose(runtime);
}

// A slot nothing implements fails and names its table and itself, rather than succeeding quietly.
VTEST(an_unimplemented_slot_names_its_table) {
  const unsigned char uuid[16] = {0xd4, 0x08, 0x20, 0x55, 0xbd, 0xe6, 0x70, 0x4b,
                                  0x8d, 0x34, 0xba, 0x12, 0x3c, 0x66, 0xe1, 0xf2};
  const void* table = nullptr;
  VCHECK(cuGetExportTable(&table, reinterpret_cast<const CUuuid*>(uuid)) == CUDA_SUCCESS);
  using Slot = uintptr_t (*)(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
  const Slot slot = reinterpret_cast<Slot>(static_cast<void* const*>(table)[2]);
  std::FILE* file = std::tmpfile();
  VCHECK(file != nullptr);
  const int saved = dup(2);
  dup2(fileno(file), 2);
  const uintptr_t result = slot(0, 0, 0, 0, 0, 0);
  std::fflush(stderr);
  dup2(saved, 2);
  close(saved);
  std::rewind(file);
  std::string said(4096, '\0');
  said.resize(std::fread(said.data(), 1, said.size(), file));
  std::fclose(file);
  VCHECK(result == CUDA_ERROR_NOT_SUPPORTED);
  VCHECK_CONTAINS(said, "d4082055bde6704b8d34ba123c66e1f2 slot 2 is not implemented");
}

VTEST_MAIN
