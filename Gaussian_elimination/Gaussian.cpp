#include <mpi.h>
#include <iostream>
#include <vector>
using namespace std;

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int m = 4;
    int n = 5;

    vector<double>row(n);
    vector<double> A;
    if(rank == 0) {
     A = {2,1,-1,3,8,1,1,1,-1,-2,3,2,-1,0,6,0,4,3,2,-8};
    }
    MPI_Scatter(A.data(),n ,MPI_DOUBLE,row.data(),n,MPI_DOUBLE,0,MPI_COMM_WORLD);

    for(int i = 0; i<m ; i++){
        vector<double>pivotRow(n);
        if(rank == i)
            pivotRow = row;
        
        MPI_Bcast(pivotRow.data(),n,MPI_DOUBLE,i,MPI_COMM_WORLD);

        if(rank > i){
            double pivot = pivotRow[i];
            double mul = row[i];
            for(int j = i;j < n;j++)
                row[j] -= mul*(pivotRow[j]/pivot);
        }
    }

    MPI_Gather(row.data(),n,MPI_DOUBLE,A.data(),n,MPI_DOUBLE,0,MPI_COMM_WORLD);
    if(rank == 0){
        cout<<"Row Echelon Form: "<<endl;
        for(int i = 0; i<m ; i++){
            for(int j = 0; j<n ; j++){
                cout<<A[i*n + j]<<" ";
            }
            cout<<endl;
        }
    }

    vector<double> ans(m);
    ans[m-1] = A[(m-1)*n + (n-1)]/A[(m-1)*n + (n-2)];
    for(int i = m-2; i>=0 ; i--){
        double sum = 0;
        for(int j = i+1; j < n-1 ; j++){
            sum += A[i*n + j]*ans[j];
        }
        ans[i] = (A[i*n + (n-1)] - sum)/A[i*n + i];
    }
    if(rank == 0){
        cout<<"Solution: "<<endl;
        for(int i = 0; i<m ; i++){
            cout<<ans[i]<<endl;
        }
    }

    MPI_Finalize();
    return 0;
}
