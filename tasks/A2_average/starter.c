#include <stdio.h>

int main(void) {
    int n, i, x;
    int sum = 0;
    float average;

    scanf("%d", &n);
    for (i = 0; i < n; i++) {
        scanf("%d", &x);
        total += x;
    }

    average = sum / n;
    printf("%.2f\n", average);
    return 0;
}
