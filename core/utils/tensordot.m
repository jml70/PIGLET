function AB = tensordot(A, B, dim)
    % evaluate the inner product of A with the multi-dimensional array B
    % along the dimension dim
    % e.g.  dim = 1, A * B(:,i,j,k, ...)
    %       dim = 2, A * B(i,:,j,k, ...)
    arguments
        A       (:,:)
        B       
        dim     (1,1) {mustBePositive,mustBeInteger} = 1
    end
    M       = size(A,1);
    N       = size(A,2);
    sz      = size(B);
    n_dims  = ndims(B);
    assert(N == sz(dim), 'size(A,2) must match size(B,dim)')

    order   = [dim, setdiff(1:n_dims,dim)];
    AB      = pagemtimes(A, permute(B, order));
    AB      = ipermute(AB, order);