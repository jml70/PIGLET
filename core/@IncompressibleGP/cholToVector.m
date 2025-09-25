function L_w_vec = cholToVector(obj, L_w_matrix)
    % cholToVector Converts a lower triangular matrix (Cholesky factor) L_w to a vector of its elements.
    % Inputs:
    %   L_w_matrix: (MD x MD) lower triangular matrix.
    % Outputs:
    %   L_w_vec: (vector) elements of the lower triangular matrix L_w.

    M       = size(obj.centers, 2);
    MD      = M * obj.spatialDimension;

    % Get linear indices of the lower triangular part
    lower_tri_indices = tril(true(MD));
    
    % Extract the elements into a vector
    L_w_vec = L_w_matrix(lower_tri_indices);
end