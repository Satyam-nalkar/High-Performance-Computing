#include <mpi.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
using namespace std;

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int m = 0, n = 0;
    vector<double> A;

    // Rank 0 reads matrix
    if (rank == 0)
    {
        ifstream fin("input.txt");
        fin >> m >> n;        // e.g. 4 5
        A.resize(m * n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                fin >> A[i * n + j];
        fin.close();
    }

    // Broadcast size to all
    MPI_Bcast(&m, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int rowsPerProc = m / size;
    int remainder = m % size; // agar m divisible nahi hai size se

    // Allocate local rows
    int localRows = rowsPerProc + (rank < remainder ? 1 : 0);
    vector<double> local(localRows * n);

    // Prepare counts and displacements for scatter
    vector<int> sendcounts(size), displs(size);
    int offset = 0;
    for (int i = 0; i < size; i++)
    {
        sendcounts[i] = (rowsPerProc + (i < remainder ? 1 : 0)) * n;
        displs[i] = offset;
        offset += sendcounts[i];
    }

    // Scatter matrix
    MPI_Scatterv(A.data(), sendcounts.data(), displs.data(), MPI_DOUBLE, local.data(), localRows * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Gaussian Elimination with Partial Pivoting 
    for (int k = 0; k < m; k++)
    {
        // Find pivot row (global index)
        int pivotRow = k;
        double maxVal = 0.0;

        if (rank == 0) // rank 0 finds pivot among all rows
        {
            for (int i = k; i < m; i++)
            {
                double val = fabs(A[i * n + k]);
                if (val > maxVal)
                {
                    maxVal = val;
                    pivotRow = i;
                }
            }
        }

        // Broadcast pivotRow index to all
        MPI_Bcast(&pivotRow, 1, MPI_INT, 0, MPI_COMM_WORLD);

        // Swap pivot row with k-th row if needed
        if (pivotRow != k)
        {
            int ownerK = -1, ownerPivot = -1;
            int localIndexK = -1, localIndexPivot = -1;

            // Determine owners and local indices
            for (int i = 0, row = 0; i < size; i++)
            {
                int rows = rowsPerProc + (i < remainder ? 1 : 0);
                if (k >= row && k < row + rows)
                {
                    ownerK = i;
                    localIndexK = k - row;
                }
                if (pivotRow >= row && pivotRow < row + rows)
                {
                    ownerPivot = i;
                    localIndexPivot = pivotRow - row;
                }
                row += rows;
            }

            vector<double> rowK(n), rowPivot(n);

            // Rank owners copy their rows
            if (rank == ownerK)
            {
                for (int j = 0; j < n; j++)
                    rowK[j] = local[localIndexK * n + j];
            }
            if (rank == ownerPivot)
            {
                for (int j = 0; j < n; j++)
                    rowPivot[j] = local[localIndexPivot * n + j];
            }

            MPI_Bcast(rowK.data(), n, MPI_DOUBLE, ownerK, MPI_COMM_WORLD);
            MPI_Bcast(rowPivot.data(), n, MPI_DOUBLE, ownerPivot, MPI_COMM_WORLD);


            if (rank == ownerK)
            {
                for (int j = 0; j < n; j++)
                    local[localIndexK * n + j] = rowPivot[j];
            }
            if (rank == ownerPivot)
            {
                for (int j = 0; j < n; j++)
                    local[localIndexPivot * n + j] = rowK[j];
            }
        }

        // Determine owner of current pivot row
        int owner = -1, localPivotIndex = -1;
        for (int i = 0, row = 0; i < size; i++)
        {
            int rows = rowsPerProc + (i < remainder ? 1 : 0);
            if (k >= row && k < row + rows)
            {
                owner = i;
                localPivotIndex = k - row;
                break;
            }
            row += rows;
        }

        vector<double> pivotRowData(n);
        if (rank == owner)
        {
            for (int j = 0; j < n; j++)
                pivotRowData[j] = local[localPivotIndex * n + j];
        }

        MPI_Bcast(pivotRowData.data(), n, MPI_DOUBLE, owner, MPI_COMM_WORLD);

        // Elimination
        for (int r = 0; r < localRows; r++)
        {
            int globalRow = (rank < remainder) ? rank * (rowsPerProc + 1) + r : rank * rowsPerProc + remainder + r;
            if (globalRow > k)
            {
                double factor = local[r * n + k] / pivotRowData[k];
                for (int j = k; j < n; j++)
                    local[r * n + j] -= factor * pivotRowData[j];
            }
        }
    }

    // Gather results
    MPI_Gatherv(local.data(), localRows * n, MPI_DOUBLE,
                A.data(), sendcounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // ---------- Back-substitution on Rank 0 ----------
    if (rank == 0)
    {
        vector<double> x(m);

        for (int i = m - 1; i >= 0; i--)
        {
            double sum = 0;
            for (int j = i + 1; j < m; j++)
                sum += A[i * n + j] * x[j];

            x[i] = (A[i * n + (n - 1)] - sum) / A[i * n + i];
        }

        ofstream fout("output.txt");

        fout << "Upper Triangular Matrix:\n";
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
                fout << A[i * n + j] << " ";
            fout << "\n";
        }

        fout << "\nSolution:\n";
        for (int i = 0; i < m; i++)
            fout << "x" << i + 1 << " = " << x[i] << "\n";

        fout.close();
        cout << "Output written to output.txt\n";
    }

    MPI_Finalize();
    return 0;
}
