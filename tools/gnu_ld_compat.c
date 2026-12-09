#include <process.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
int main(int argc, char** argv) {
    const char* ld = getenv("AX7020_GNU_LD");
    if (!ld || !*ld) {
        fputs("Set AX7020_GNU_LD to the Vitis GNU ld executable.\n", stderr);
        return 2;
    }
    const char** args = calloc((size_t)argc + 1, sizeof(*args));
    if (!args) return 2;
    int used = 0;
    args[used++] = ld;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--no-dynamicbase") != 0)
            args[used++] = argv[i];
    }
    const intptr_t status = _spawnv(_P_WAIT, ld, args);
    free(args);
    if (status == -1) { perror("GNU ld"); return 2; }
    return (int)status;
}
