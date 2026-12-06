#include <windows.h>
#include <stdio.h>
typedef int (__cdecl *fn_ver)(int *);
typedef int (__cdecl *fn_init)(unsigned int);
typedef int (__cdecl *fn_cnt)(int *);
int main(int argc, char **argv) {
    HMODULE h = LoadLibraryA(argc > 1 ? argv[1] : "nvcuda.dll");
    if (!h) { printf("load failed %lu\n", GetLastError()); return 1; }
    fn_ver ver = (fn_ver)GetProcAddress(h, "cuDriverGetVersion");
    fn_init ini = (fn_init)GetProcAddress(h, "cuInit");
    fn_cnt cnt = (fn_cnt)GetProcAddress(h, "cuDeviceGetCount");
    if (ver) { int v = -1; int rc = ver(&v); printf("cuDriverGetVersion rc=%d version=%d\n", rc, v); } else printf("no cuDriverGetVersion export\n");
    if (ini) { printf("cuInit rc=%d\n", ini(0)); }
    if (cnt) { int n = -1; printf("cuDeviceGetCount rc=%d n=%d\n", cnt(&n), n); }
    return 0;
}
