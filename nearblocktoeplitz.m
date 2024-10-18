function [T, tbar] = nearblocktoeplitz(S, blockidx)
    % T = nearblocktoeplitz(S, blockidx)
    % find the nearest block symmetric Toeplitz matrix (in the least-squares sense)
    % to the matrix S

    N           = size(S,1);
    assert(size(S,2) == N, 'S must be a square matrix');
    M           = size(blockidx, 1); % number of blocks
    assert(mod(N, M) == 0, 'size(S,1) must be an integer multiple of size(B,1)');
    blocksize   = N/M;

    %% find coefficients of each block Toeplitz matrix
    % extract blocks 
    Sblocks         = mat2cell(S, ones(1,M)*blocksize, ones(1,M)*blocksize);
    % allocate memory for block coefficients
    t               = zeros(blocksize, M, M);
    for b = 1 : M^2        
        %% average elements along diagonals
        for i = 1 : blocksize
            t(i,b)  = mean([diag(Sblocks{b}, i-1); diag(Sblocks{b}, -i+1)]);
        end
    end

    %% average together blocks with same index
    [i_unique,~,ic] = unique(blockidx, 'sorted');
    n_unique        = length(i_unique);
    tbar            = zeros(blocksize, n_unique);
    for n = 1 : n_unique
        sameidx     = blockidx == i_unique(n);
        tbar(:,n)   = mean(t(:, sameidx), 2);
    end
    
    %% construct nearest matrix with same block Toeplitz structure
    ic      = reshape(ic, size(blockidx));
    T       = blocktoeplitz(tbar, ic);
