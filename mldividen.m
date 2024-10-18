function x = mldividen(A, y, dim)
    % find the solution of
    %   A_ij * x_j = y_i
    % for index i along specified dimension
    assert(size(A, 1) == size(y, dim), 'size(A,1) must match size(y,%d)', dim);
    N       = ndims(y);
    sz_y    = size(y);

    %% permute y so that dim is along first dimension of y
    order   = [dim, setdiff(1:N, dim)];
    y       = permute(y, order);

    %% solve
    Ainv    = pinv(full(A));
    x       = Ainv * y(:,:);
    sz_x    = size(y);
    sz_x(1) = size(A,2);
    x       = reshape(x, sz_x);
    x       = ipermute(x, order);
end
