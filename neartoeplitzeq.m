function neartoeplitzeq(S, A, b)
    % construct a toeplitz matrix
    %   T = toeplitz(t)
    % which is nearest in the Frobenius norm sense to S
    % subject to the equality constraint
    %   A*t = b

    N   = size(S,1);
    assert(size(S,2) == N, 'expected S to be square');
    assert(size(A,2) == N, 'expected size(A,2) == size(S,1)');

    %% construct basis
    C   = cell(1,N);
    for i = 1 : N
        % toeplitz basis matrix
        g   = sparse(i,1,1,N,1);
        G   = toeplitz(g);
        C{i}= G(:);
    end
    C   = cell2mat(C);

    %% solve for optimal toeplitz matrix
    t   = lsqlin(C, S(:), [], [], A, b);
end