Checkpoint Coordinado y Rollback Recovery en MPI

Prototipo de tolerancia a fallos que implementa checkpointing coordinado
y recuperación (rollback recovery) sobre un cómputo distribuido con MPI.

Requisitos


OpenMPI (mpicc, mpirun)


Compilar

bashmpicc -o checkpoint_mpi checkpoint_mpi.c

Ejecutar normalmente (sin fallo)

bashrm -f checkpoint_rank_*.dat
mpirun -n 3 ./checkpoint_mpi

Simular un fallo y recuperarse

bash# 1. Limpiar checkpoints previos
rm -f checkpoint_rank_*.dat

# 2. Activar la simulación de fallo (el proceso 1 abortará en la iteración 7)
touch simular_fallo.flag

# 3. Ejecutar - el job terminará abruptamente
mpirun -n 3 ./checkpoint_mpi

# 4. Desactivar la simulación de fallo
rm -f simular_fallo.flag

# 5. Volver a ejecutar - ahora se recupera desde el último checkpoint (iteración 5)
mpirun -n 3 ./checkpoint_mpi

Diseño


Cada proceso guarda su estado (próxima iteración + suma parcial) cada 5
iteraciones, tras sincronizarse con MPI_Barrier (checkpoint coordinado).
Al iniciar, cada proceso busca su archivo checkpoint_rank_<N>.dat; si
existe, recupera el estado y continúa (rollback recovery); si no, inicia
desde cero.
El resultado final es determinístico y verificable: la suma global de
los 3 procesos tras 20 iteraciones debe ser 1260.00.
