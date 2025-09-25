function addFieldTrainingData(obj, u_field)
    % addFieldTrainingData(xp, u_field)
    % adds velocity fluctuation field training data 
    % to build a two point correlation function
    % 
    % Input:
    %   u_field (n_x1,3,n_x2,n_x3,n_t) 
    %           velocity fluctuation field sampled on regular grid
    %           in space is defined by (obj.x1vec, obj.x2vec, obj.x3vec)
    %           there are optionally n_t different realisations
    arguments
        obj     (1,1)           ChannelGP
        u_field (:,3,:,:,:)
    end

    %% check input size
    n_paths  = size(u_field, 5);     % number of different realisations
    n_spline = obj.n_basis(1);     % number of basis functions in x1 direction
    n_k2     = obj.n_k2;           % number of inducing points in x2 direction
    n_k3     = obj.n_k3;           % number of inducing points in x3 direction

    assert(obj.timeDimension == false, 'only single time correlation is supported');
    assert(size(u_field, 1) == obj.n_x(1), 'size(u_field,1) must match length(obj.x1vec)')
    
    if obj.MaskInducingPoints
        % if enabled, we mask inducing points outside of obj.x2vec and obj.x3vec
        if( size(u_field, 3) == obj.n_x(2) && size(u_field, 4) == obj.n_x(3) )
            % if input field is defined on truncated domain, pad with zeros
            u_field     = padarray(u_field, [0 0 obj.n_k2-obj.n_x(2) obj.n_k3-obj.n_x(3) 0], 0, 'post');
        end
        % define input mask for truncated domain
        mask_x2         = reshape((1:obj.n_k2)<=obj.n_x(2), 1, 1, obj.n_k2, 1, 1);
        mask_x3         = reshape((1:obj.n_k3)<=obj.n_x(3), 1, 1, 1, obj.n_k3, 1);
    else
        % if disabled, do not mask inducing points
        mask_x2         = true(1,1,n_k2,1,1);
        mask_x3         = true(1,1,1,n_k3,1);
    end
    assert(size(u_field, 3) == obj.n_k2, 'size(u_field,3) must match length(obj.r2vec) or length(obj.x2vec)')
    assert(size(u_field, 4) == obj.n_k3, 'size(u_field,4) must match length(obj.r3vec) or length(obj.x3vec)')
    % apply mask to input field
    u_field             = u_field .* mask_x2 .* mask_x3;

    %% fourier transform the different realisations of the process
    % Fourier transform over x2 and x3 direction
    u_fourier           = fft(fft(u_field,[],3),[],4);
    % permute to (n_paths,n_x1*3,n_x2,n_x3) order
    u_fourier           = reshape(u_fourier, 3*n_spline, n_k2, n_k3, n_paths);
    u_fourier           = permute(u_fourier, [4 1 2 3]);

    %% find weights which bias training data
    rho_x2_four         = fft(1*mask_x2(:)', obj.n_k2, 2);
    rho_x3_four         = fft(1*mask_x3(:)', obj.n_k3, 2);
    obj.rho_train_x2    = ifft(abs(rho_x2_four).^2, 'symmetric');
    obj.rho_train_x3    = ifft(abs(rho_x3_four).^2, 'symmetric');

    %% evaluate outer product of training data 
    % permute to (n_paths,n_x1*3,n_x2,n_x3) order
    u_fourier           = reshape(u_fourier, 3*n_spline, n_k2, n_k3, n_paths);
    u_fourier           = permute(u_fourier, [4 1 2 3]);
    % evaluate average outer product under Fourier shift
    R_train             = pagemtimes(u_fourier, 'ctranspose', u_fourier, 'none') / n_paths;
    % reshape back to (n_x1,3,n_x1,3,n_x2,n_x3)
    R_train             = reshape(R_train, [obj.n_x(1) 3 obj.n_x(1) 3 obj.n_k2 obj.n_k3]);

    %% profile of conditional variance
    % this is only ever determined from masked input points
    uiuj_profile        = zeros(n_spline, 3, 3);
    for i = 1 : 3
        for j = 1 : 3
            ui = u_field(:, i, 1:obj.n_x(2), 1:obj.n_x(3));
            uj = u_field(:, j, 1:obj.n_x(2), 1:obj.n_x(3));
            uiuj_profile(:,i,j) = mean(ui.*uj,[3 4]);
        end
    end

    %% accumulate training data
    obj.uiuj_train      = obj.uiuj_train    + uiuj_profile;
    obj.R_phys_four     = obj.R_phys_four   + R_train;
    obj.n_train_hyper   = obj.n_train_hyper + 1;
end
