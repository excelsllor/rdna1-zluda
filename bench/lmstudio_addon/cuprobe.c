// Minimal probe: does CUDA 11's runtime reach ZLUDA and enumerate a device?
// No CUDA headers needed -- everything is resolved with GetProcAddress so the same probe can be
// pointed at cudart64_110.dll (what LM Studio's ggml-cuda.dll uses) or directly at nvcuda.dll.
#include <windows.h>
#include <stdio.h>

typedef int (__cdecl *fn_get_count)(int *);
typedef int (__cdecl *fn_get_ver)(int *);
typedef const char *(__cdecl *fn_get_errstr)(int);
typedef int (__cdecl *fn_cu_init)(unsigned int);
typedef int (__cdecl *fn_cu_count)(int *);

int main(int argc, char **argv) {
    const char *lib = argc > 1 ? argv[1] : "cudart64_110.dll";
    HMODULE h = LoadLibraryA(lib);
    if (!h) { printf("LoadLibrary(%s) FAILED gle=%lu\n", lib, GetLastError()); return 1; }
    printf("LoadLibrary(%s) OK\n", lib);

    /* try the driver API first (nvcuda exposes these) */
    fn_cu_init cuInit = (fn_cu_init)GetProcAddress(h, "cuInit");
    fn_cu_count cuCount = (fn_cu_count)GetProcAddress(h, "cuDeviceGetCount");
    if (cuInit && cuCount) {
        int rc = cuInit(0);
        printf("cuInit(0) = %d\n", rc);
        int n = -1;
        rc = cuCount(&n);
        printf("cuDeviceGetCount = %d, count = %d\n", rc, n);
    } else {
        printf("driver API not exported by this library\n");
    }

    /* then the runtime API (cudart exposes these) */
    fn_get_count cudaCount = (fn_get_count)GetProcAddress(h, "cudaGetDeviceCount");
    fn_get_ver cudaVer = (fn_get_ver)GetProcAddress(h, "cudaRuntimeGetVersion");
    fn_get_errstr errStr = (fn_get_errstr)GetProcAddress(h, "cudaGetErrorString");
    if (cudaVer) { int v = 0; int rc = cudaVer(&v); printf("cudaRuntimeGetVersion rc=%d ver=%d\n", rc, v); }
    if (cudaCount) {
        int n = -1;
        int rc = cudaCount(&n);
        printf("cudaGetDeviceCount rc=%d count=%d", rc, n);
        if (errStr) printf(" (%s)", errStr(rc) ? errStr(rc) : "null");
        printf("\n");
    } else {
        printf("runtime API not exported by this library\n");
    }
    return 0;
}
