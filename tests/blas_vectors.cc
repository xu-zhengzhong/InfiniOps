#include <infini/ops.h>
#include <infini/rt.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace {

namespace blas = infini::ops::blas;
namespace rt = infini::rt::runtime;
using infini::ops::Config;
using infini::ops::DataType;
using infini::ops::Device;
using infini::ops::Handle;
using infini::ops::Tensor;

void Check(bool passed, const char* operation) {
  if (!passed) {
    std::fprintf(stderr, "Failed to %s.\n", operation);
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const bool check_prepared =
      argc == 2 && std::strcmp(argv[1], "--check-prepared-rejection") == 0;
  const Device device{infini::rt::runtime_device_type(), 0};
  Check(device.type() != Device::Type::kCpu && rt::SetDevice(0) == rt::kSuccess,
        "select the accelerator");

  // The scalar is at index 0. The stride-2 vectors span 1 to 5 and 7 to 11.
  using Buffer = std::array<float, 13>;
  constexpr Buffer kInput{-2, 1, 99, -2, 99, 4, 99, -3, 99, 5, 99, 7, 99};
  void* data = nullptr;
  Check(rt::Malloc(&data, sizeof(kInput)) == rt::kSuccess, "allocate storage");
  constexpr auto kFloat = DataType::kFloat32;
  const Tensor alpha{data, {}, kFloat, device, {}};
  const auto vector = [&](int start, Tensor::Stride step, Tensor::Size n = 3) {
    return Tensor{
        static_cast<float*>(data) + start, {n}, kFloat, device, {step}};
  };
  const auto run = [&](auto call, const Buffer& expected,
                       const char* operation) {
    Check(rt::Memcpy(data, kInput.data(), sizeof(kInput),
                     rt::kMemcpyHostToDevice) == rt::kSuccess,
          "upload inputs");
    call();
    Buffer actual;
    Check(rt::DeviceSynchronize() == rt::kSuccess &&
              rt::Memcpy(actual.data(), data, sizeof(actual),
                         rt::kMemcpyDeviceToHost) == rt::kSuccess,
          "read results");
    Check(std::memcmp(actual.data(), expected.data(), sizeof(actual)) == 0,
          operation);
  };

  for (int dx : {2, -2}) {
    for (int dy : {2, -2}) {
      const auto x = vector(3 - dx, dx);
      const auto y = vector(9 - dy, dy);
      auto copy = kInput;
      auto swap = kInput;
      auto axpy = kInput;
      for (int i = -1; i <= 1; ++i) {
        const int a = 3 + i * dx;
        const int b = 9 + i * dy;
        copy[b] = kInput[a];
        swap[b] = kInput[a];
        swap[a] = kInput[b];
        axpy[b] += kInput[0] * kInput[a];
      }
      run([&] { blas::Copy::Call(x, y); }, copy, "copy signed strides");
      run([&] { blas::Swap::Call(x, y); }, swap, "swap signed strides");
      run([&] { blas::Axpy::Call(alpha, x, y); }, axpy,
          "accumulate signed strides");
      if (check_prepared && dx > 0 && dy > 0) {
        auto op = blas::Axpy::Make(alpha, x, y);
        run([&] { (*op)(Handle{}, alpha, x, y); }, axpy, "run prepared AXPY");
        run([&] { (*op)(Handle{}, alpha, x, vector(2, 2)); }, kInput,
            "reject overlapping spans on a prepared operator");
      }
    }
  }

  const auto x = vector(1, 2);
  auto scaled = kInput;
  for (int i : {1, 3, 5}) scaled[i] *= kInput[0];
  run([&] { blas::Scal::Call(alpha, x); }, scaled, "scale a strided vector");
  run(
      [&] {
        try {
          blas::Scal::Call(alpha, vector(5, -2));
        } catch (const std::invalid_argument&) {
          return;
        }
        Check(false, "reject a negative scaling increment");
      },
      kInput, "preserve a rejected scaling input");

  constexpr auto kTooLarge =
      std::int64_t{1} + std::numeric_limits<std::int32_t>::max();
  Check(!blas::Scal::CanMake(Config{}, alpha, vector(1, 1, kTooLarge)),
        "reject a length above INT32_MAX");
  const auto out = vector(7, 1, 1);
  Check(blas::Copy::CanMake(Config{}, vector(1, -1, 1), out),
        "accept a negative copy increment");
  for (Tensor::Stride step : {std::int64_t{0}, kTooLarge, -kTooLarge - 1}) {
    Check(!blas::Copy::CanMake(Config{}, vector(1, step, 1), out),
          "reject a zero or out-of-range increment");
  }

  // Only query eligibility for synthetic addresses that wrap the byte span.
  constexpr auto kLast = std::numeric_limits<std::uintptr_t>::max() - 3;
  const Tensor low{reinterpret_cast<void*>(4), {3}, kFloat, device, {-2}};
  const Tensor high{reinterpret_cast<void*>(kLast), {3}, kFloat, device, {2}};
  Check(!blas::Copy::CanMake(Config{}, low, x) &&
            !blas::Copy::CanMake(Config{}, high, x),
        "reject unrepresentable byte spans");
  Check(rt::Free(data) == rt::kSuccess, "free storage");
}
