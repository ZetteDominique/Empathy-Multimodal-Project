#include <stdio.h>

int main(void) {
    int n, i, x;
    int max = 0;

    scanf("%d", &n);
    for (i = 0; i < n; i++) {
        scanf("%d", &x);
        if (i == 0 || x > max) {
            max = x;
        }
    }

    printf("%d\n", max);
    return 0;
}
