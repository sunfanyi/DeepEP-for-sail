#pragma once

#include <exception>
#include <string>
#include <sstream>

#ifndef EP_STATIC_ASSERT
#define EP_STATIC_ASSERT(cond, reason) static_assert(cond, reason)
#endif

class EPException : public std::exception {
private:
    std::string message = {};

public:
    explicit EPException(const char* name, const char* file, const int line, const std::string& error) {
        std::stringstream ss;
        ss << name << " exception (" << file << ":" << line << "): " << error;
        message = ss.str();
    }

    const char* what() const noexcept override { return message.c_str(); }
};

#define EPExceptionWithLineInfo(name, message) EPException(name, __FILE__, __LINE__, message)

#ifndef EP_HOST_ASSERT
#define EP_HOST_ASSERT(cond)                                           \
    do {                                                               \
        if (not(cond)) {                                               \
            throw EPException("Assertion", __FILE__, __LINE__, #cond); \
        }                                                              \
    } while (0)
#endif

#ifndef EP_HOST_ASSERT_MSG
#define EP_HOST_ASSERT_MSG(cond, ...)                                       \
    do {                                                                    \
        if (not(cond)) {                                                    \
            std::stringstream ss__;                                         \
            ss__ << #cond << " | " << __VA_ARGS__;                          \
            throw EPException("Assertion", __FILE__, __LINE__, ss__.str()); \
        }                                                                   \
    } while (0)
#endif

#ifndef EP_HOST_UNREACHABLE
#define EP_HOST_UNREACHABLE(reason) (throw EPException("Assertion", __FILE__, __LINE__, reason))
#endif

#ifndef EP_DEVICE_ASSERT
#define EP_DEVICE_ASSERT(cond)                                                             \
    do {                                                                                   \
        if (not(cond)) {                                                                   \
            printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
            __trap();                                                                      \
        }                                                                                  \
    } while (0)
#endif

#ifndef EP_UNIFIED_ASSERT
#ifdef __HGGC_ARCH__
#define EP_UNIFIED_ASSERT(cond) EP_DEVICE_ASSERT(cond)
#else
#define EP_UNIFIED_ASSERT(cond) EP_HOST_ASSERT(cond)
#endif
#endif

#ifndef HGGC_RUNTIME_CHECK
#define HGGC_RUNTIME_CHECK(cmd) \
do { \
    const auto e = (cmd); \
    if (e != hggcSuccess) { \
        std::stringstream ss; \
        ss << static_cast<int>(e) << " (" << hggcGetErrorName(e) << ", " << hggcGetErrorString(e) << ")"; \
        throw EPException("HGGC runtime", __FILE__, __LINE__, ss.str()); \
    } \
} while (0)
#endif

#ifndef HGGC_DRIVER_CHECK
#define HGGC_DRIVER_CHECK(cmd) \
do { \
    const auto e = (cmd); \
    if (e != HGGC_SUCCESS) { \
        std::stringstream ss; \
        const char *name, *info; \
        hgGetErrorName(e, &name), hgGetErrorString(e, &info); \
        ss << static_cast<int>(e) << " (" << name << ", " << info << ")"; \
        throw EPException("HGGC driver", __FILE__, __LINE__, ss.str()); \
    } \
} while (0)
#endif

#ifndef PCCL_CHECK
#define PCCL_CHECK(cmd) \
do { \
    const auto e = (cmd); \
    if (e != pcclSuccess) { \
        std::stringstream ss; \
        ss << static_cast<int>(e) << " (" << pcclGetLastError(nullptr) << ")"; \
        throw EPException("PCCL", __FILE__, __LINE__, ss.str()); \
    } \
} while (0)
#endif

#ifndef HGML_CHECK
#define HGML_CHECK(cmd) \
do { \
    hgmlReturn_t e = (cmd); \
    if( e != HGML_SUCCESS ) { \
        std::stringstream ss; \
        ss << static_cast<int>(e) << " (" << hgmlErrorString(e) << ")"; \
        throw EPException("HGML", __FILE__, __LINE__, ss.str()); \
    } \
} while (0)
#endif

#ifndef HGGC_CHECK
#define HGGC_CHECK(cmd) HGGC_RUNTIME_CHECK(cmd)
#endif

#ifndef HG_CHECK
#define HG_CHECK(cmd) HGGC_DRIVER_CHECK(cmd)
#endif
