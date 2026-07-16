/*
 * checkpoint_mpi.c
 * Prototipo de tolerancia a fallos: Checkpoint Coordinado y Rollback Recovery
 *
 * Diseño:
 *   - Cada proceso MPI ejecuta un computo iterativo simple (acumulacion,
 *     simulando una suma de vectores progresiva).
 *   - Cada CHECKPOINT_INTERVAL iteraciones, TODOS los procesos se
 *     sincronizan con MPI_Barrier antes de guardar su estado local en
 *     disco. Esto es un CHECKPOINT COORDINADO: garantiza que el conjunto
 *     de checkpoints de todos los procesos representa un corte consistente
 *     del estado global (todos "del mismo instante logico").
 *   - Un fallo se simula abortando intencionalmente un proceso especifico
 *     en una iteracion especifica, controlado por la presencia de un
 *     archivo bandera (simular_fallo.flag).
 *   - Al reiniciar el programa, cada proceso busca su archivo de
 *     checkpoint local. Si existe, recupera el estado y continua
 *     (ROLLBACK RECOVERY); si no, comienza desde cero.
 *
 * Compilacion:
 *   mpicc -o checkpoint_mpi checkpoint_mpi.c
 *
 * Ejecucion normal (sin fallo):
 *   mpirun -n 3 ./checkpoint_mpi
 *
 * Simular un fallo:
 *   touch simular_fallo.flag
 *   mpirun -n 3 ./checkpoint_mpi     (el proceso 1 abortara en iteracion 7)
 *   rm simular_fallo.flag
 *   mpirun -n 3 ./checkpoint_mpi     (se recupera desde el ultimo checkpoint)
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_ITER            20   /* total de iteraciones del computo       */
#define CHECKPOINT_INTERVAL   5   /* se guarda checkpoint cada 5 iteraciones */
#define ITER_FALLO            7   /* iteracion en la que se simula el fallo */
#define RANK_FALLO            1   /* proceso que simula el fallo            */
#define ARCHIVO_BANDERA_FALLO "simular_fallo.flag"

/* Estructura que representa el estado critico que debe sobrevivir a un fallo */
typedef struct {
    int    siguiente_iteracion; /* proxima iteracion a ejecutar             */
    double suma_parcial;        /* resultado acumulado del computo          */
} EstadoCheckpoint;

/* Nombre de archivo de checkpoint especifico para cada proceso (rank) */
static void nombre_archivo_checkpoint(int rank, char *buffer, size_t tam) {
    snprintf(buffer, tam, "checkpoint_rank_%d.dat", rank);
}

/* Guarda el estado actual del proceso en su archivo de checkpoint local */
static void guardar_checkpoint(int rank, const EstadoCheckpoint *estado) {
    char nombre[64];
    nombre_archivo_checkpoint(rank, nombre, sizeof(nombre));

    FILE *f = fopen(nombre, "wb");
    if (f == NULL) {
        fprintf(stderr, "Proceso %d: ERROR al escribir checkpoint.\n", rank);
        return;
    }
    fwrite(estado, sizeof(EstadoCheckpoint), 1, f);
    fclose(f);
}

/* Intenta cargar el checkpoint del proceso. Devuelve 1 si lo encontro. */
static int cargar_checkpoint(int rank, EstadoCheckpoint *estado) {
    char nombre[64];
    nombre_archivo_checkpoint(rank, nombre, sizeof(nombre));

    FILE *f = fopen(nombre, "rb");
    if (f == NULL) {
        return 0; /* no existe checkpoint previo */
    }
    size_t leidos = fread(estado, sizeof(EstadoCheckpoint), 1, f);
    fclose(f);
    return leidos == 1;
}

int main(int argc, char *argv[]) {
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 3) {
        if (rank == 0) {
            fprintf(stderr, "Este programa requiere al menos 3 procesos MPI.\n");
        }
        MPI_Finalize();
        return 1;
    }

    /* ── ROLLBACK: intentar recuperar el estado guardado ────────────── */
    EstadoCheckpoint estado;
    int recuperado = cargar_checkpoint(rank, &estado);

    if (recuperado) {
        printf("[Proceso %d] Checkpoint encontrado -> recuperando desde "
               "iteracion %d (suma parcial = %.2f)\n",
               rank, estado.siguiente_iteracion, estado.suma_parcial);
    } else {
        estado.siguiente_iteracion = 0;
        estado.suma_parcial = 0.0;
        printf("[Proceso %d] Sin checkpoint previo -> iniciando desde cero.\n", rank);
    }
    fflush(stdout);

    /* Barrera inicial: asegura que el mensaje de recuperacion de todos
       los procesos se imprima antes de comenzar el computo */
    MPI_Barrier(MPI_COMM_WORLD);

    /* ── COMPUTO PRINCIPAL ───────────────────────────────────────────── */
    for (int i = estado.siguiente_iteracion; i < MAX_ITER; i++) {

        /* Computo simulado: suma de vectores progresiva.
           Formula deterministica -> el resultado final no depende de
           si hubo o no un fallo/reinicio en el camino. */
        estado.suma_parcial += (double)(rank + 1) * (double)(i + 1);
        estado.siguiente_iteracion = i + 1;

        /* ── SIMULACION DE FALLO ──────────────────────────────────────
           Si el archivo bandera existe, el proceso RANK_FALLO aborta
           intencionalmente al llegar a ITER_FALLO, simulando un crash. */
        FILE *bandera = fopen(ARCHIVO_BANDERA_FALLO, "r");
        if (bandera != NULL) {
            fclose(bandera);
            if (rank == RANK_FALLO && i == ITER_FALLO) {
                printf("[Proceso %d] *** FALLO SIMULADO en iteracion %d "
                       "(suma parcial antes de morir = %.2f) ***\n",
                       rank, i, estado.suma_parcial);
                fflush(stdout);
                exit(1);  /* Aborta el proceso: simula un crash real */
            }
        }

        /* ── CHECKPOINT COORDINADO ────────────────────────────────────
           Cada CHECKPOINT_INTERVAL iteraciones, todos los procesos se
           sincronizan con una barrera ANTES de guardar. Esto garantiza
           que ningun proceso guarde un checkpoint "mas adelantado" que
           otro: el corte global es consistente. */
        if (estado.siguiente_iteracion % CHECKPOINT_INTERVAL == 0) {
            MPI_Barrier(MPI_COMM_WORLD);
            guardar_checkpoint(rank, &estado);
            printf("[Proceso %d] Checkpoint coordinado guardado "
                   "(iteracion %d, suma parcial = %.2f)\n",
                   rank, estado.siguiente_iteracion, estado.suma_parcial);
            fflush(stdout);
        }
    }

    printf("[Proceso %d] Computo finalizado. Suma parcial final = %.2f\n",
           rank, estado.suma_parcial);
    fflush(stdout);

    /* Combinar resultados de todos los procesos para verificar consistencia */
    double suma_global = 0.0;
    MPI_Reduce(&estado.suma_parcial, &suma_global, 1, MPI_DOUBLE, MPI_SUM,
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("=== SUMA GLOBAL DE TODOS LOS PROCESOS: %.2f ===\n", suma_global);
    }

    MPI_Finalize();
    return 0;
}
