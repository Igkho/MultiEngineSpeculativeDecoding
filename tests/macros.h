#ifndef ASSERT_CUDA_SUCCESS
#define ASSERT_CUDA_SUCCESS(expr)                                       \
    do {                                                                \
        auto _res = (expr);                                             \
        if (cuda::CudaError::IsFailure(_res)) {                         \
            cuda::CudaError _err(ERROR_SOURCE, _res);                   \
            FAIL() << _err.Text();                                      \
        }                                                               \
    } while (0)
#endif