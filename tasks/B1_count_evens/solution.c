#include <stdio.h>

int main(void) {
    int n, i, x;
    int evens = 0;

    scanf("%d", &n);
    for (i = 0; i < n; i++) {
        scanf("%d", &x);
        if (x % 2 == 0) {
            evens++;
        }
    }

    printf("%d\n", evens);
    return 0;
}
