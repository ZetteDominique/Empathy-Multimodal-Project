#include <stdio.h>

int main(void) {
    int n, i;
    int arr[100] = {0};
    int sum = 0

    scanf("%d", &n);
    for (i = 0; i < n; i++) {
        scanf("%d", &arr[i]);
    }

    for (i = 1; i <= n; i++) {
        sum += arr[i];
    }

    printf("%d\n", sum);
    return 0;
}
