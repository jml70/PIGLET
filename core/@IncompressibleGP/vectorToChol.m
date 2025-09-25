function L_w_matrix = vectorToChol(obj, L_w_vec)
    % vectorToChol Converts a vector of lower triangular elements to a lower triangular matrix (Cholesky factor) L_w.
    % Inputs:
    %   L_w_vec: (vector) elements of the lower triangular matrix L_w.
    % Outputs:
    %   L_w_matrix: (MD x MD) lower triangular matrix.

    M       = size(obj.centers, 2);
    MD      = M * obj.spatialDimension;

    L_w_matrix = zeros(MD, MD);
    
    % Get linear indices of the lower triangular part
    lower_tri_indices = tril(true(MD));
    
    % Map the vector elements to the matrix using these indices
    L_w_matrix(lower_tri_indices) = L_w_vec;
end