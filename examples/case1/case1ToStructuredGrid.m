function U = case1ToStructuredGrid(U, n_grid)
    % case1ToStructuredGrid
    % reshape data from unstructured grid in OpenFOAM output
    % to structured grid
    %
    % Input:
    %   U   3 x prod(n_grid) velocity on cell centroids
    % Output:
    %   U   n_grid(1) x n_grid(2) x n_grid(3) x 3
    %       velocity on structured grid
    
    U           = reshape(U, [3 n_grid(1) n_grid(2)/2 n_grid(3)/2 2 2]);
    U           = permute(U, [2 3 5 4 6 1]);
    U           = reshape(U, [n_grid 3]);
