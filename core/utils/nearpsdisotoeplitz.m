function S = nearpsdisotoeplitz(S, A, b, maxiter)
    % Tplus = nearpsdisotoeplitz(S, maxiter)
    %
    % find the nearest positive semi-definite Toeplitz matrix to S by the
    % method of alternating projections
    arguments
        S           (:,:)
        A           (:,:)
        b           (:,1)
        maxiter     (1,1) {mustBePositive,mustBeInteger} = 1000
    end

    N           = size(S,1)/2;
    assert(size(S,2) == 2*N, 'S must be a square matrix');

    %% project onto Toeplitz matrix
    S           = nearisotoeplitz(S, A, b);

    %% iteratively enforce positive definite condition
    iter = 0;
    while iter < maxiter
        %% project onto nearest positive definite matrix
        % we take advantage of the block structure of S
        %   S = [S11 0
        %        0   S22]
        % 
        S11         = S(1:N, 1:N);
        S22         = S(N+1:end,N+1:end);
        [S11,lam11] = nearpsd(S11);
        [S22,lam22] = nearpsd(S22);
        S           = blkdiag(S11,S22);
        lam         = [lam11; lam22];
        % check convergence
        if min(lam) > 0
            % solution is already positive definite
            return;
        end
        %% project onto Toeplitz matrix
        S       = nearisotoeplitz(S, A, b);
        iter    = iter+1;
    end
    warning('reached iteration limit')