function addEnsembleTrainingData(obj, pos, vel, weights, meanWeights)
    % addEnsembleTrainingData
    % 
    % adds a set of realisations of the process weights to the training data
    % to update the estimate of model hyperparameters later
    % 
    % Input parameters:
    %   pos        (3,P)   spatial coordinates of input points used to generate ensemble
    %   vel        (3,P)   velocity at input points
    %   weights    (n_spline,3,n_k2,n_k3,n_paths)
    %               conditional realisations of process weights
    %               given the input data
    %   meanWeights (n_spline,3,n_k2,n_k3)
    %              mean of the conditional distribution
    arguments
        obj         (1,1)       ChannelGP
        pos         (3,:)       double 
        vel         (3,:)       double
        weights     (:,3,:,:,:) double
        meanWeights (:,3,:,:)   double
    end
    %% validate inputs
    P               = size(pos,2);
    n_spline        = obj.n_basis(1);
    n_k2            = obj.n_k2;
    n_k3            = obj.n_k3;
    n_paths         = size(weights,5);
    assert(obj.timeDimension == false, 'only single time correlation is supported')
    assert(size(vel,2) == P, 'vel must have size (3,%d)', P);
    assert(size(weights,1) == n_spline && size(weights,2) == 3 && ...
        size(weights,3) == n_k2 && size(weights,4) == n_k3, ...
        'weights must have size (%d,3,%d,%d,n_paths)', n_spline, n_k2, n_k3);
    assert(size(meanWeights,1) == n_spline && size(meanWeights,2) == 3 && ...
        size(meanWeights,3) == n_k2 && size(meanWeights,4) == n_k3, ...
        'meanWeights must have size (%d,3,%d,%d)', n_spline, n_k2, n_k3);

        
    fprintf('   adding %d realisations to sample...\n', n_paths);
    %% evaluate noise on conditional paths
    % this takes a sample of the realisations of the Gaussian process
    % and compares their values to the observations to infer the noise
    input               = vel; % 3,P
    input_interp        = obj.evaluateWeightsAt(weights, pos);% 3,P,n_paths
    input_noise         = input - input_interp;% 3,P,n_paths
    % noise statistics
    input_energy        = mean(input.^2,'all');
    input_noise_energy  = mean(input_noise.^2, 'all');
    input_SNR           = input_energy/input_noise_energy;
    % average noise on each data point over n_paths realisations
    input_noise_var     = mean(input_noise.^2,[2 3]);
    % update model of noise
    obj.CtY_noise       = obj.CtY_noise + input_noise_var * P;
    obj.CtC_noise       = obj.CtC_noise + eye(3) * P;
    obj.n_train_noise   = obj.n_train_noise + P;

    fprintf('      mean square signal: %g\n', input_energy);
    fprintf('      mean square noise:  %g %g %g\n', input_noise_var);
    if isscalar(obj.noiseVariance)
        fprintf('      model noise:        %g\n', obj.noiseVariance);
    else
        fprintf('      model noise:        %g %g %g\n', obj.noiseVariance);
    end
    fprintf('      estimated SNR:      %.1f dB\n', 10*log10(input_SNR));

    %% evaluate velocity fluctuation on uniform grid in x2 and x3 direction
    % (x1g,obj.r2vec,obj.r3vec)
    Phi         = obj.splinebasis(obj.x1vec); % P x n_spline
    % for some reason, orientation of r2 and r3 direction seems to be
    % flipped... unless we apply complex conjugate here...
    u_prime     = pagemtimes(full(Phi), conj(weights - obj.meanWeight));
    u_prime     = ifft(ifft(u_prime,[],4),[],3,'symmetric');
    % check: does this correspond to the data at query points?
    %[x1m,x2m,x3m]=ndgrid(obj.x1vec,obj.x2vec,obj.x3vec);
    %query       = [x1m(:) x2m(:) x3m(:)]';
    %ui_query    = obj.evaluateWeightsAt(weights, query);
    %ui_query    = reshape(ui_query, [3 obj.n_x n_paths]);
    %ui_query    = permute(ui_query, [2 1 3 4 5]);
    %norm(ui_phys_paths(:,:,1:obj.n_x(2),1:obj.n_x(3),:) - ui_query,'fro')
    
    %% mask inducing points if required
    if obj.MaskInducingPoints
        % define input mask for truncated domain
        mask_x2         = reshape((1:obj.n_k2)<=obj.n_x(2), 1, 1, obj.n_k2, 1, 1);
        mask_x3         = reshape((1:obj.n_k3)<=obj.n_x(3), 1, 1, 1, obj.n_k3, 1);
    else
        % if disabled, do not mask inducing points
        mask_x2         = true(1,1,n_k2,1,1);
        mask_x3         = true(1,1,1,n_k3,1);
    end
    % apply mask to input field
    u_prime             = u_prime .* mask_x2 .* mask_x3;

    %% fourier transform the different realisations of the process
    % Fourier transform over x2 and x3 direction
    u_fourier           = fft(fft(u_prime,[],3),[],4);
    % permute to (n_paths,n_x1*3,n_x2,n_x3) order
    u_fourier           = reshape(u_fourier, 3*n_spline, n_k2, n_k3, n_paths);
    u_fourier           = permute(u_fourier, [4 1 2 3]);

    %% find weights which bias training data
    rho_x2_four         = fft(1*mask_x2(:)', obj.n_k2, 2);
    rho_x3_four         = fft(1*mask_x3(:)', obj.n_k3, 2);
    obj.rho_train_x2    = ifft(abs(rho_x2_four).^2, 'symmetric');
    obj.rho_train_x3    = ifft(abs(rho_x3_four).^2, 'symmetric');

    %% evaluate outer product of training data 
    % evaluate average outer product under Fourier shift
    R_train             = pagemtimes(u_fourier, 'ctranspose', u_fourier, 'none') / n_paths;
    % reshape back to (n_x1,3,n_x1,3,n_x2,n_x3)
    R_train             = reshape(R_train, [obj.n_x(1) 3 obj.n_x(1) 3 obj.n_k2 obj.n_k3]);

    %% profile of conditional variance
    % this is only ever determined from masked input points
    uiuj_profile        = zeros(n_spline, 3, 3);
    for i = 1 : 3
        for j = 1 : 3
            ui = u_prime(:, i, 1:obj.n_x(2), 1:obj.n_x(3));
            uj = u_prime(:, j, 1:obj.n_x(2), 1:obj.n_x(3));
            uiuj_profile(:,i,j) = mean(ui.*uj,[3 4]);
        end
    end

    %% accumulate training data
    obj.uiuj_train      = obj.uiuj_train    + uiuj_profile;
    obj.R_phys_four     = obj.R_phys_four   + R_train;
    obj.n_train_hyper   = obj.n_train_hyper + 1;
    % accumulate mean weights
    obj.meanWeightSum   = obj.meanWeightSum + meanWeights;
    obj.nWeightSum      = obj.nWeightSum    + 1;

    %% debug: plot conditional realisations
    return;
    [u_input, U_input] = obj.reynolds(pos, vel);
    for p = 1 : n_paths
        %%
        figure(100);
        clf;
        font_size=28;
        c       = 2;
        scale   = .4;
        ix3     = floor(length(obj.x3vec)/2);
        u_field = u_prime(:,:,:,:,p);
        u_field = permute(u_field, [1 3 4 2]);
        x1      = obj.x1vec;
        x2      = (0:obj.n_k2-1)*mean(diff(obj.x2vec));
        [x1m,x2m]=ndgrid(x1,x2);
        bg      = u_field(:,:,ix3,c);

        % background
        h = pcolor(x2, x1, bg);
        set(h,'edgecolor', 'none', 'FaceColor', 'interp');
        hold on;
        % reconstructed vectors
        hvec = quiversc(x2m, x1m, u_field(:,:,ix3,2), u_field(:,:,ix3,1), scale, 'k');
        % data points
        rng = pos(3,:)>obj.x3vec(ix3-1) & pos(3,:) < obj.x3vec(ix3+1);
        plot(pos(2,rng), pos(1,rng), 'ro', 'markerfacecolor', 'r', 'markersize', 4);
        % quiver
        hdata = quiversc(pos(2,rng), pos(1,rng), u_input(2,rng), u_input(1,rng), scale, 'r');
        set([hdata hvec],'linewidth',1.5)
        
        axis equal tight xy;
        cb=colorbar;
        cmap=flip(brewermap(64,'RdBu'));
        caxis([-1 1]*0.3)
        colormap(cmap);
        ylim(obj.x1vec([1 end]));
        xlim(obj.x2vec([1 end]));
        title(cb,'$u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
        set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    
        ylabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
        xlabel('$x_1/h$', 'interpreter', 'latex', 'fontsize', font_size);
        title(sprintf('Monte Carlo Sample %d',p), 'interpreter', 'latex', 'fontsize', font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        set(gcf,'color','w');
        drawnow;
        %figstr=sprintf('efdc/path%03d.png', p);
        %exportgraphics(gcf, figstr, 'ContentType', 'image', 'Resolution', 300);
        pause(1)
    end
