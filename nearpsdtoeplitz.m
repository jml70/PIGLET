function S = nearpsdtoeplitz(S, maxiter, blockorder)
    % Tplus = nearpsdtoeplitz(S, maxiter)
    %
    % find the nearest positive semi-definite Toeplitz matrix to S by the
    % method of alternating projections
    arguments
        S           (:,:)
        maxiter     (1,1) {mustBePositive,mustBeInteger} = 1000
        blockorder  (:,:) = 1;
    end

    N           = size(S,1);
    assert(size(S,2) == N, 'S must be a square matrix');
    M           = size(blockorder,1);
    assert(size(blockorder,2) == M, 'block order must be square');
    assert(mod(N,M)==0, 'block order matrix size must be an integer multiple of size(S,1)');
    assert(isequal(blockorder,blockorder'), 'block order matrix must be symmetric');

    %% project onto Toeplitz matris
    S           = nearblocktoeplitz(S, blockorder);

    %% iteratively enforce positive definite condition
    iter = 0;
    while iter < maxiter
        %% project onto positive definite matrix
        [S,lam] = nearpsd(S);
        % check convergence
        if min(lam) > 0
            % solution is already positive definite
            return;
        end
        %% project onto Toeplitz matrix
        if numel(blockorder) == 1
            S   = neartoeplitz(S);
        else
            S   = nearblocktoeplitz(S, blockorder);
        end
        iter    = iter+1;
    end
    warning('reached iteration limit')