function h = chol2vec(L)
    % h = chol2vec(L)
    % encode N x N upper triangular complex matrix L into N^2 x 1 real vector h
    %
    % Input:
    %   L   upper triangular N x N complex matrix, e.g. from Cholesky
    %   decomposition
    % Output:
    %   h   vector encoding elements of L
    arguments
        L       (:,:)   double
    end
    H = real(L) + imag(L');
    h = H(:);
end
