function T = neartoeplitz(S)
    % T = neartoeplitz(S)
    %
    % find the nearest symmetric toeplitz matrix T to the symmetric matrix
    % S, in the Frobenius norm sense

    N=size(S,1);
    assert(size(S,2)==N, 'S must be a square matrix');
    % ensure symmetry
    S=1/2*(S+S');
    
    %% evaluate mean of diagonal entries
    t = zeros(N,1);
    for i = 1 : N
        %% average elements along diagonals
        t(i)    = mean([diag(S, i-1); diag(S, -i+1)]);
    end

    %% construct toeplitz matrix
    T           = toeplitz(t);
end