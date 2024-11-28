function Rij = covarianceTensorApproximate(obj, xp, xq, m, n)
    % covarianceTensor(xp, xq, m, n)
    % 
    % Evaluate the two-point covariance R(xp, xq) for
    % all pairs of data points xp and xq
    %
    % use spline interpolation to accelerate the evaluation
    %
    % Input:
    %   xp      (3,P)   3D spatial coordinates of P points at tau(m)
    %   xq      (3,Q)   3D spatial coordinates of Q points at tau(n)
    %   m       (1,1)   time lag for first set of feature points
    %   n       (1,1)   time lag for second set of feature points
    %   deriv   (1,6)   spatial derivative to evaluate = [0 0 0 0 0 0]
    % Output:
    %   R       (3,P,3,Q) covariance between velocity vectors
    arguments
        obj     (1,1) GPChannelFlowCorrelation
        xp      (3,:) double
        xq      (3,:) double
        m       (1,1) double {mustBePositive,mustBeInteger} = 1
        n       (1,1) double {mustBePositive,mustBeInteger} = 1
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);
    assert(m <= obj.featureDimension, 'time lag m=%d should be in interval [1,%d]', m, obj.featureDimension);
    assert(n <= obj.featureDimension, 'time lag n=%d should be in interval [1,%d]', n, obj.featureDimension);
    icorrel     = obj.pairmap(m, n); % index of correlation function
    assert(obj.splineorder==3, 'this implementation requires third order b splines')

    %% exhaustively index all pairs
    [pp,qq]     = ndgrid(1:P, 1:Q);
    % sort by r3*L2 + r2 to improve cache efficiency
    order       = mod(xq(3,:) - xp(3,:).', obj.domain(3))*obj.domain(2) ...
                + mod(xq(2,:) - xp(2,:).', obj.domain(2));
    [~,order]   = sort(order(:));
    pp          = pp(order(:));
    qq          = qq(order(:));

    %% evaluate spline basis functions
    B0_p        = (obj.splinebasis(xp(1,:),0));
    B0_q        = (obj.splinebasis(xq(1,:),0));

    % obtain the non-zero spline coefficients in vals
    % and their associated column index in cols
    [xPcoef,xPind] = maxk(B0_p, 4, 2, 'ComparisonMethod', 'abs');% P x 4
    [xQcoef,xQind] = maxk(B0_q, 4, 2, 'ComparisonMethod', 'abs');% Q x 4

    % right shape for later
    xPcoef      = reshape(full(xPcoef), [P 4 1 1 1]);
    xQcoef      = reshape(full(xQcoef), [Q 1 4 1 1]);
    xPind       = reshape(full(xPind),  [P 4 1 1 1]);
    xQind       = reshape(full(xQind),  [Q 1 4 1 1]);

    %% preallocate memory
    n_spline    = obj.n_basis(1);
    n_k2        = obj.n_k2;
    n_k3        = obj.n_k3;

    %% inverse transform
    Rij_phys    = ifft(ifft(obj.Rij_four,[],6),[],5,'symmetric');
    % Rij_four is size (n_spline,3,n_spline,3,n_k2,n_k3)
    % reorder to (3,3,n_spline,n_spline,n_k2,n_k3)
    Rij_phys    = permute(Rij_phys, [2 4 1 3 5 6]);

    %% build covariance tensor entries
    chunksize   = 16;
    nPairs      = numel(pp);
    nChunks     = ceil(nPairs/chunksize);
    chunkstart  = 1 : chunksize : nPairs;
    chunkend    = min(chunkstart+chunksize-1, nPairs);
    Rij         = cell(1,1,nChunks);
    
    parfor c = 1 : nChunks
        %% get relative separation
        ppchunk = pp(chunkstart(c):chunkend(c));
        qqchunk = qq(chunkstart(c):chunkend(c));
        r2      = xq(2,qqchunk) - xp(2,ppchunk);
        r3      = xq(3,qqchunk) - xq(3,ppchunk);
        chunklen= numel(ppchunk);

        %% evaluate coefficients
        [r2ind,r2coef,r3ind,r3coef] = obj.psplinebasis(r2,r3);
        
        %% evaluate coefficients of Hadamard inner product
        % coefficients in (n_spline,n_spline,n_k2,n_k3) array
        r2coef  = reshape(r2coef, [chunklen 1 1 4 1]);
        r3coef  = reshape(r3coef, [chunklen 1 1 1 4]);
        bigcoef = xPcoef(ppchunk,:,:,:,:) ...
                .*xQcoef(qqchunk,:,:,:,:) ...
                .*r2coef.*r3coef;
        % indices into (n_spline,n_spline,n_k2,n_k3) array
        r2ind   = reshape(r2ind, [chunklen 1 1 4 1]);
        r3ind   = reshape(r3ind, [chunklen 1 1 1 4]);
        bigind  = xPind(ppchunk,:,:,:,:) ...
                + n_spline*(xQind(qqchunk,:,:,:,:)-1) ...
                + n_spline^2*(r2ind-1) ...
                + n_spline^2*n_k2*(r3ind-1);

        %% evaluate inner product      
        bigvals = Rij_phys(:,:,bigind);
        bigvals = reshape(bigvals, [3 3 size(bigind)]);
        bigprod = sum(shiftdim(bigcoef,-2) .* bigvals, [4 5 6 7]);
        % bigprod is size 3,3,chunklen <=> (i,j,p)
        Rij{1,1,c}=bigprod;
    end

    %% undo ordering
    Rij             = cell2mat(Rij);
    Rij(:,:,order)  = Rij;%
    %[~,order]       = sort(order(:));
    %Rij             = Rij(:,:,order);
    clear order;
    Rij             = reshape(Rij, [3 3 P Q]);
    Rij             = permute(Rij, [1 3 2 4]); % 3 x P x 3 x Q
end
%{
    %% sort by x1,x1' coordinate
    % this streamlines memory access to take advantage of cache better
    [~,porder]  = sort(xp(1,:));
    [~,qorder]  = sort(xq(1,:));
    xp          = xp(:,porder);
    xq          = xq(:,qorder);

    %% evaluate spline basis functions
    B0_p    = (obj.splinebasis(xp(1,:),0));
    B0_q    = (obj.splinebasis(xq(1,:),0));

    % obtain the non-zero spline coefficients in vals
    % and their associated column index in cols
    [xPcoef,xPind] = maxk(B0_p, 4, 2, 'ComparisonMethod', 'abs');% P x 4
    [xQcoef,xQind] = maxk(B0_q, 4, 2, 'ComparisonMethod', 'abs');% P x 4

    % right shape for later
    xPcoef  = reshape(full(xPcoef), [P 4 1 1 1]);
    xQcoef  = reshape(full(xQcoef), [Q 1 4 1 1]);
    xPind   = reshape(full(xPind),  [P 4 1 1 1]);
    xQind   = reshape(full(xQind),  [Q 1 4 1 1]);

    %% preallocate memory
    n_spline= obj.n_basis(1);
    n_k2    = obj.n_k2;
    n_k3    = obj.n_k3;

    %% inverse transform
    Rij_phys= ifft(ifft(obj.Rij_four,[],6),[],5,'symmetric');
    % Rij_four is size (n_spline,3,n_spline,3,n_k2,n_k3)
    % reorder to (3,3,n_spline,n_spline,n_k2,n_k3)
    Rij_phys= permute(Rij_phys, [2 4 1 3 5 6]);

    %% iterate over columns q
    Rij   = cell(1,1,1,Q);
    parfor q = 1 : Q
        %% get relative coordinates
        r2      = xq(2,q) - xp(2,:);
        r3      = xq(3,q) - xp(3,:);

        %% evaluate coefficients
        [r2ind,r2coef,r3ind,r3coef] = obj.psplinebasis(r2,r3);
        
        %% evaluate coefficients of Hadamard inner product
        % coefficients in (n_spline,n_spline,n_k2,n_k3) array
        r2coef  = reshape(r2coef, [P 1 1 4 1]);
        r3coef  = reshape(r3coef, [P 1 1 1 4]);
        bigcoef = xPcoef.*xQcoef(q,:,:,:,:).*r2coef.*r3coef;
        % indices into (n_spline,n_spline,n_k2,n_k3) array
        r2ind   = reshape(r2ind, [P 1 1 4 1]);
        r3ind   = reshape(r3ind, [P 1 1 1 4]);
        bigind  = xPind ...
                + n_spline*(xQind(q,:,:,:,:)-1) ...
                + n_spline^2*(r2ind-1) ...
                + n_spline^2*n_k2*(r3ind-1);

        %% evaluate inner product      
        bigvals = Rij_phys(:,:,bigind);
        bigvals = reshape(bigvals, [3 3 size(bigind)]);
        bigprod = sum(shiftdim(bigcoef,-2) .* bigvals, [4 5 6 7]);
        % bigprod is size 3,3,P <=> (i,j,p)
        bigprod = permute(bigprod, [1 3 2]); % (i,p,j,1)
        Rij{1,1,1,q}=bigprod;
    end
    
    %% reshape output
    Rij     = cell2mat(Rij);

    %% undo sort
    Rij(:,porder,:,qorder) = Rij;
end
%}