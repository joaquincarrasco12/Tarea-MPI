#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 512
#define ITER 1000

#define IDX(i,j) ((i)*(local_cols+2)+(j))

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /*--------------------------------------------------*/
    /* Parámetros 1D                                   */
    /*--------------------------------------------------*/

    int local_rows = N / size;
    int local_cols = N;

    int north = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int south = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    /*--------------------------------------------------*/
    /* Memoria                                          */
    /*--------------------------------------------------*/

    double *u = calloc((local_rows + 2) * (local_cols + 2), sizeof(double));
    double *u_new = calloc((local_rows + 2) * (local_cols + 2), sizeof(double));
    double *rho = calloc((local_rows + 2) * (local_cols + 2), sizeof(double));

    for(int i = 0; i < (local_rows + 2)*(local_cols + 2); i++)
        rho[i] = 1.0;

    /*--------------------------------------------------*/
    /* Tiempo                                           */
    /*--------------------------------------------------*/

    double start = MPI_Wtime();

    for(int iter = 0; iter < ITER; iter++)
    {
        /*----------------------------------------------*/
        /* SOLO intercambio norte-sur                  */
        /*----------------------------------------------*/

        MPI_Sendrecv(
            &u[IDX(1,1)], local_cols, MPI_DOUBLE, north, 0,
            &u[IDX(local_rows+1,1)], local_cols, MPI_DOUBLE, south, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );

        MPI_Sendrecv(
            &u[IDX(local_rows,1)], local_cols, MPI_DOUBLE, south, 1,
            &u[IDX(0,1)], local_cols, MPI_DOUBLE, north, 1,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );

        /*----------------------------------------------*/
        /* Jacobi                                       */
        /*----------------------------------------------*/

        for(int i = 1; i <= local_rows; i++)
        {
            for(int j = 1; j <= local_cols; j++)
            {
                u_new[IDX(i,j)] =
                    0.25 *
                    (
                        u[IDX(i+1,j)] +
                        u[IDX(i-1,j)] +
                        u[IDX(i,j+1)] +
                        u[IDX(i,j-1)] -
                        rho[IDX(i,j)]
                    );
            }
        }

        /* swap */
        double *tmp = u;
        u = u_new;
        u_new = tmp;
    }

    double end = MPI_Wtime();

    /*--------------------------------------------------*/
    /* Tiempo global                                   */
    /*--------------------------------------------------*/

    double local_time = end - start;
    double global_time;

    MPI_Reduce(&local_time, &global_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if(rank == 0)
    {
        printf("=== VERSION 1D ===\n");
        printf("Procesos : %d\n", size);
        printf("Tiempo   : %f segundos\n", global_time);
    }

    free(u);
    free(u_new);
    free(rho);

    MPI_Finalize();
    return 0;
}