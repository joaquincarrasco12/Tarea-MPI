#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);


    /* Parámetros                                       */


    int N = 512;
    int ITER = 1000;


    /* Topología cartesiana 2D                          */


    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);

    int periods[2] = {0, 0};

    MPI_Comm cart_comm;

    MPI_Cart_create(
        MPI_COMM_WORLD,
        2,
        dims,
        periods,
        0,
        &cart_comm
    );

    int north, south;
    int west, east;

    MPI_Cart_shift(cart_comm, 0, 1, &north, &south);
    MPI_Cart_shift(cart_comm, 1, 1, &west, &east);


    /* Tamaño del bloque local                          */


    int local_rows = N / dims[0];
    int local_cols = N / dims[1];


    /* Reserva de memoria      */


    double *u = (double *)calloc(
        (local_rows + 2) * (local_cols + 2),
        sizeof(double));

    double *u_new = (double *)calloc(
        (local_rows + 2) * (local_cols + 2),
        sizeof(double));

    double *rho = (double *)calloc(
        (local_rows + 2) * (local_cols + 2),
        sizeof(double));

    int i, j;

    for(i = 0; i < (local_rows + 2) * (local_cols + 2); i++)
    {
        rho[i] = 1.0;
    }

    #define IDX(i,j) ((i)*(local_cols+2)+(j))


    /* Tipo derivado para columnas                      */


    MPI_Datatype column_type;

    MPI_Type_vector(
        local_rows,
        1,
        local_cols + 2,
        MPI_DOUBLE,
        &column_type
    );

    MPI_Type_commit(&column_type);


    /* Jacobi                                           */


    double start = MPI_Wtime();

    int iter;

    for(iter = 0; iter < ITER; iter++)
    {

        /* Intercambios                     */


        MPI_Sendrecv(
            &u[IDX(1,1)],
            local_cols,
            MPI_DOUBLE,
            north,
            0,

            &u[IDX(local_rows+1,1)],
            local_cols,
            MPI_DOUBLE,
            south,
            0,

            cart_comm,
            MPI_STATUS_IGNORE
        );

        MPI_Sendrecv(
            &u[IDX(local_rows,1)],
            local_cols,
            MPI_DOUBLE,
            south,
            1,

            &u[IDX(0,1)],
            local_cols,
            MPI_DOUBLE,
            north,
            1,

            cart_comm,
            MPI_STATUS_IGNORE
        );





        MPI_Sendrecv(
            &u[IDX(1,1)],
            1,
            column_type,
            west,
            2,

            &u[IDX(1,local_cols+1)],
            1,
            column_type,
            east,
            2,

            cart_comm,
            MPI_STATUS_IGNORE
        );

        MPI_Sendrecv(
            &u[IDX(1,local_cols)],
            1,
            column_type,
            east,
            3,

            &u[IDX(1,0)],
            1,
            column_type,
            west,
            3,

            cart_comm,
            MPI_STATUS_IGNORE
        );


        /* Actualización Jacobi          */


        for(i = 1; i <= local_rows; i++)
        {
            for(j = 1; j <= local_cols; j++)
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

        double *tmp = u;
        u = u_new;
        u_new = tmp;
    }

    double end = MPI_Wtime();


    /* Tiempo máximo                                    */
    

    double local_time = end - start;
    double global_time;

    MPI_Reduce(
        &local_time,
        &global_time,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    if(rank == 0)
    {
        printf("Procesos : %d\n", size);
        printf("Grid MPI : %d x %d\n", dims[0], dims[1]);
        printf("Tiempo   : %f segundos\n", global_time);
    }

    MPI_Type_free(&column_type);

    free(u);
    free(u_new);
    free(rho);

    MPI_Comm_free(&cart_comm);

    MPI_Finalize();

    return 0;
}