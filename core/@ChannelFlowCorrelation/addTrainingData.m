function addTrainingData(obj, xp_t, up_t, excludeself)
    % addTrainingData(xp, up, xq, uq)
    % adds training data to build a two point correlation function
    % 
    % correlation is built from all possible pairs of points 
    %   xp_t{m}(:,p)   and xp_t{n}(:,q) 
    % and their associated features
    %   up_t{m}(:,p)   and up_t{n}(:,q)
    % at times 
    %   m = obj.tau(i) and n = obj.tau(j)
    % where
    %   p = 1..P(m)    and q=1..P(n)
    % 
    % Input:
    %   xp_t    (1,:)   cell
    %       3D spatial coordinates of P scattered data points
    %       contains (3,P(m)) double arrays of coordinates
    %   up_t    (1,:)   cell
    %       3D velocity data sampled at each point p and lag m
    %           (obj.lags(m), xp_t{m}(:,p))
    arguments
        obj     (1,1)   ChannelFlowCorrelation
        xp_t    (1,:)   cell
        up_t    (1,:)   cell
        excludeself (1,1) logical = true
    end
    M       = obj.featureDimension;
    assert(M == 1, 'ChannelFlowCorrelation.addTrainingData only implemented for M=1');
    
    % xp_t must be right size
    assert(size(xp_t,2) == obj.featureDimension, 'xp_t must be a cell vector [1,%d]', M);
    assert(size(up_t,2) == obj.featureDimension, 'up_t must be a cell vector [1,%d]', M);
    % check elements of xp_t are matrices
    assert(all(cellfun(@(x)ismatrix(x),xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),up_t)), 'up_t must be a cell array of 3 x P(m) matrices');
    % check matrices are 3 x ? ...
    assert(all(cellfun(@(x)size(x,1)==3,xp_t)), 'xp_t must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)size(x,1)==3,up_t)), 'up_t must be a cell array of 3 x P(m) matrices');
    % check second dimension of matrices match
    P       = cellfun(@(x) size(x,2), xp_t);
    u_P     = cellfun(@(x) size(x,2), up_t);
    for m = 1 : M
        assert(u_P(m) == P(m), 'size(up_t{%d}) must match size(xp_t{%d})', m, m);
    end
    usegpu          = gpuDeviceCount() > 0;
    %% evaluate velocity fluctuation
    for m = 1 : M
        up_t{m}     = obj.reynolds(xp_t{m}, up_t{m}, m);
    end

    %% sort input along x1 direction for speed
    pos             = xp_t{1}';
    vel             = up_t{1}';
    [~,ord]         = sort(pos(:,1));
    pos             = pos(ord,:);
    vel             = vel(ord,:);

    %% evaluate spline basis functions
    % basis function at each of m knots
    B0_m             = obj.splinebasis(pos(:,1)', 0);
    % B0_m is P x n_basis(1)

    %% add training data for variance
    UiUj            = reshape(vel, [P 1 3]) .* vel; % P x 3 x 3 array
    obj.CtC_UU      = obj.CtC_UU    + B0_m.' * B0_m;
    obj.CtY_UU      = obj.CtY_UU    + reshape(B0_m.' * UiUj(:,:), [obj.n_basis(1) 3 3]);

    %% evaluate RDF in x2,x3 direction
    n_x2            = obj.n_x(3);
    n_x3            = obj.n_x(4);
    n_basis         = obj.n_basis(1);
    % evaluate fourier transform over x2,x3 direction
    weights         = ones(P,1);
    [w_hat,k2,k3]   = nufft2grid(weights, pos(:,[2 3]), obj.n_x([3 4]), obj.domain([2 3]));
    assert(isequal(k2, obj.k2vec), 'expected wavenumber vector in x2 dimension to match');
    assert(isequal(k3, obj.k3vec), 'expected wavenumber vector in x3 dimension to match');
    RDF             = w_hat .* conj(w_hat);
    RDF             = RDF - P*excludeself;  % exclude self contribution
    nPairsAdded     = P*(P-1*excludeself);  % number of pairs excluding self
    obj.RDF_yz{1}   = obj.RDF_yz{1}   + RDF;
    obj.nPairsAdded = obj.nPairsAdded + nPairsAdded;

    %% evaluate nonuniform fourier transform
    % weight velocity by basis function
    B0_u1           = full(weights .* vel(:,1) .* B0_m); % u1 velocity weighted basis function
    B0_u2           = full(weights .* vel(:,2) .* B0_m); % u2 velocity weighted basis function
    B0_u3           = full(weights .* vel(:,3) .* B0_m); % u3 velocity weighted basis function
    B0_w            = full(weights .* B0_m);             % weighted basis function
    B0_hat          = zeros(n_x2, n_x3, obj.n_basis(1));
    ui_hat          = zeros(n_x2, n_x3, obj.n_basis(1), 3);
    for m = 1 : obj.n_basis(1)
        B0_hat(:,:,m)    = nufft2grid(B0_w(:,m),  pos(:,[2 3]), [n_x2 n_x3], obj.domain([2 3]));
        ui_hat(:,:,m,1)  = nufft2grid(B0_u1(:,m), pos(:,[2 3]), [n_x2 n_x3], obj.domain([2 3]));
        ui_hat(:,:,m,2)  = nufft2grid(B0_u2(:,m), pos(:,[2 3]), [n_x2 n_x3], obj.domain([2 3]));
        ui_hat(:,:,m,3)  = nufft2grid(B0_u3(:,m), pos(:,[2 3]), [n_x2 n_x3], obj.domain([2 3]));
    end
    B0_hat          = permute(B0_hat, [3 1 2]);     % n_basis(1) x n_x2 x n_x3
    ui_hat          = permute(ui_hat, [3 1 2 4]);   % n_basis(1) x n_x2 x n_x3 x 3

    %% evaluate cospectrum contribution for all particle pairs
    % normal matrix contribution for particle pairs
    obj.CtC_cospectrum{1}    = obj.CtC_cospectrum{1} + B0_m.' * B0_m * (P-1*excludeself);
    
    % obervation matrix contribution for particle pairs
    rdf_xx_sum      = zeros(n_basis, n_basis);
    RDF_xxyz_sum    = repmat({0}, [n_basis 1]);
    cospectrum_sum  = repmat({0}, [n_basis 1]);
    [k2mat,k3mat]   = ndgrid(k2,k3);
    k2mat           = shiftdim(k2mat, -1); % 1 x n_x2 x n_x3
    k3mat           = shiftdim(k3mat, -1); % 1 x n_x2 x n_x3
    B0_full         = full(B0_m);
    B0_sum          = full(sum(B0_m, 1).');% n_basis x 1

    % convert inputs to gpuArray
    if usegpu
        k2mat           = gpuArray(k2mat);
        k3mat           = gpuArray(k3mat);
        B0_sum          = gpuArray(B0_sum);
        B0_full         = gpuArray(B0_full);
        B0_hat          = gpuArray(B0_hat);
        ui_hat          = gpuArray(ui_hat);
        pos             = gpuArray(pos);
        vel             = gpuArray(vel);
    end

    parfor m = 1 : obj.n_basis(1)
        %% find all particles p corresponding to this basis function
        pp              = find(B0_m(:,m)).';
        tic;
        
        %% accumulate over particles involved in sum
        cospectrum      = 0;
        RDF_xxyz        = 0;
        rdf_xx          = 0;
        if usegpu
            cospectrum  = gpuArray(cospectrum);
            RDF_xxyz    = gpuArray(RDF_xxyz);
            rdf_xx      = gpuArray(rdf_xx);
        end

        for p = pp
            %% contribution to two-point particle density
            phase           = exp(-1i*(k2mat*pos(p,2) + k3mat*pos(p,3)));%        1 x n_x2 x n_x3
            wp_dot_B0       = B0_full(p,m) .* phase;                    %         1 x n_x2 x n_x3
            wq_dot_B0       = B0_hat;                                   %   n_basis x n_x2 x n_x3
            % compute RDF in physical and fourier space, excluding self-interaction term
            RDF_self        = B0_full(p,m) * B0_full(p,:).';            %   n_basis x 1    x 1      
            % accumulate, excluding self-interaction term
            RDF_xxyz        = RDF_xxyz + conj(wp_dot_B0) .* wq_dot_B0 - RDF_self*excludeself;
            rdf_xx          = rdf_xx   + B0_full(p,m) * B0_sum - RDF_self*excludeself;

            %% two-point velocity cospectrum function
            %up_dot_B0       = B0_full(p,m) .* phase .* reshape(vel(p,:), [1 1 1 3 1]); 
            up_dot_B0       = B0_full(p,m) .* phase .* reshape(vel(p,:), [1 1 1 3 1]); 
            % up_dot_B0 is          1       x n_x2 x n_x3 x 3 x 1
            uq_dot_B0       = reshape(ui_hat, [n_basis n_x2 n_x3 1 3]);
            % uq_dot_B0 is          n_basis x n_x2 x n_x3 x 1 x 3   
            % cospectrum_self is    n_basis x    1 x    1 x 3 x 3
            cospectrum_self = B0_full(p,m) .* B0_full(p,:).' .* shiftdim(vel(p,:)' * vel(p,:), -3);
            cospectrum      = cospectrum + conj(up_dot_B0) .* uq_dot_B0 - cospectrum_self*excludeself;
            %cospectrum      = cospectrum + up_dot_B0 .* conj(uq_dot_B0) - cospectrum_self*excludeself;
        end 

        %% accumulate shared memory outside loop for speed
        cospectrum_sum{m}   = cospectrum_sum{m} + gather(cospectrum);
        RDF_xxyz_sum{m}     = RDF_xxyz_sum{m}   + gather(RDF_xxyz);
        rdf_xx_sum(:,m)     = rdf_xx_sum(:,m)   + gather(rdf_xx);
        fprintf('m=%d, %.2f s\n',m,toc);
    end
    % order as n_basis x 3 x n_basis x 3 x n_x2 x n_x3
    cospectrum_sum          = cell2mat(shiftdim(cospectrum_sum, -5));
    cospectrum_sum          = permute(cospectrum_sum, [6 4 1 5 2 3]);
    %cospectrum_sum          = permute(cospectrum_sum, [1 4 6 5 2 3]);
    % order as n_basis x n_basis x n_x2 x n_x3
    RDF_xxyz_sum            = cell2mat(shiftdim(RDF_xxyz_sum, -3));
    RDF_xxyz_sum            = permute(RDF_xxyz_sum, [1 4 2 3]);
    % accumulate
    obj.CtY_rdf_xx{1}       = obj.CtY_rdf_xx{1}     + rdf_xx_sum;
    obj.CtY_RDF{1}          = obj.CtY_RDF{1}        + RDF_xxyz_sum;
    obj.CtY_cospectrum{1}   = obj.CtY_cospectrum{1} + cospectrum_sum;  
    %return;
    
    %% check conjugate symmetry
    norm(obj.CtY_rdf_xx{1}-obj.CtY_rdf_xx{1}','fro')
    symerr=obj.CtY_cospectrum{1} - permute(conj(obj.CtY_cospectrum{1}), [3 4 1 2 5 6]);
    norm(symerr(:))
    symerr=obj.CtY_RDF{1} - permute(conj(obj.CtY_RDF{1}), [2 1 3 4]);
    norm(symerr(:))
end
