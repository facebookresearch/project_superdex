#ifndef OSQP_CONFIGURE_H
# define OSQP_CONFIGURE_H

# ifdef __cplusplus
extern "C" {
# endif /* ifdef __cplusplus */

/* DEBUG */
/* #undef DEBUG */

/* Operating system */
# ifdef __APPLE__
# define IS_MAC
/* #undef IS_WINDOWS */
/* #undef IS_LINUX */
# endif /* ifdef __APPLE__ */

# ifdef __linux__
# define IS_LINUX
/* #undef IS_WINDOWS */
/* #undef IS_MAC */
# endif /* ifdef __linux */

# ifdef _WIN32
/* #undef IS_MAC */
/* #undef IS_LINUX */
# define IS_WINDOWS
# endif /* ifdef _WIN32 */

/* EMBEDDED */
/* #undef EMBEDDED */

/* PRINTING */
#define PRINTING

/* PROFILING */
#ifndef OSQP_DISABLE_PROFILING
#define PROFILING
#endif /* OSQP_DISABLE_PROFILING */

/* CTRLC */
#ifndef OSQP_DISABLE_CTRLC
#define CTRLC
#endif /* OSQP_DISABLE_CTRLC */

/* DFLOAT */
/* #undef DFLOAT */

/* DLONG */
#define DLONG

/* ENABLE_MKL_PARDISO */
#define ENABLE_MKL_PARDISO

/* MEMORY MANAGEMENT */
/* #undef OSQP_CUSTOM_MEMORY */
#ifdef OSQP_CUSTOM_MEMORY
#include ""
#endif



# ifdef __cplusplus
}
# endif /* ifdef __cplusplus */

#endif /* ifndef OSQP_CONFIGURE_H */
