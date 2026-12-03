#include <stdio.h>

int main(void) {
    int n, i, x;
    int sum = 0;
    float average;

    scanf("%d", &n);
    for (i = 0; i < n; i++) {
        scanf("%d", &x);
        sum += x;
    }

    average = (float) sum / n;
    printf("%.2f\n", average);
    return 0;
}
