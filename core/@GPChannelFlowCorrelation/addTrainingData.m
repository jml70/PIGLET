function addTrainingData(obj, pos, vel, K, K_noise, K_U, K_S)
    % addTrainingData
    % 
    % adds observations to update the estimate of model hyperparameters 
    % the covariance kernel
    %   Kuu = K(pos(:,i), pos(:,j)) + Knoise
    % is provided in terms of its eigendecomposition
    %   Kuu = K_U * K_S * K_U'
    % 
    % Input parameters:
    %   pos         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: spatial coordinates of P(m) points at time tau(m)
    %   vel         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: velocity sampled at each of P(m) points
    %   K_U         (3*prod(P),n_modes) eigenvectors of velocity covariance kernel
    %   K_S         (n_modes,n_modes) eigenvalues of covariance kernel
    arguments
        obj         (1,1)   GPChannelFlowCorrelation
        pos         (1,:)   cell
        vel         (1,:)   cell
        K           (:,:)
        K_noise     (:,:)
        K_U         (:,:)   
        K_S         (:,:)
    end
    M                   = length(pos);
    assert(M == 1, 'only single time correlation is supported')
    assert(size(vel,2) == M, 'vel must be a cell vector [1,%d]', M);
    P                   = cellfun(@(x) size(x,2), pos);
    assert(all(cellfun(@(x)ismatrix(x),pos)), 'pos must be a cell array of 3 x P(m) matrices');
    assert(all(cellfun(@(x)ismatrix(x),vel)), 'vel must be a cell array of 3 x P(m) matrices');
    n_spline        = obj.n_basis(1);
    n_k2            = obj.n_k2;
    n_k3            = obj.n_k3;

    %% evaluate whitened event vector
    % convert from cell
    pos                 = pos{1};
    vel                 = vel{1};
    % get velocity fluctuation
    uprime              = obj.reynolds(pos, vel);
    % define event vector
    event               = uprime(:);
    eventsize           = length(event);
    assert(size(K_U, 1) == eventsize, 'kernel eigenvectors must be 3*size(pos{1},1)')
    % evaluate whitened event by projecting onto POD mode and
    % normalising by standard deviation
    K_sigma_vec         = diag(K_S);
    assert(all(K_sigma_vec>0), 'kernel eigenvalues must be positive');
    % solve K * event_white = event
    % U*S*U' * event_white = event
    % event_white = U*inv(S)*U' * event
    K_inv               = K_U * diag(1./K_sigma_vec) * K_U';
    K_inv               = 1/2*(K_inv+K_inv');% ensure Hermitian
    event_white         = K_inv * event;

    %% pre-compute matrix square root
    fprintf('      pre-computing covariance kernel ... ');
    t_sqrt=tic;
    obj.updateKernelStandardDeviation('ForceUpdate', false);
    fprintf('took %0.3fs\n', toc(t_sqrt));

    %% get conditional mean realisation
    weight_cond_mean    = obj.weightVector(pos, reshape(event_white, [3, P]));
    
    %% generate realisations of process on conditional paths
    % we use the Matheron update rule from Wilson (2021) to generate a set
    % of realisations of the flow field which are consistent with the
    % observations, drawn from a Gaussian distribution following the prior
    n_paths             = 3*n_spline; % number of realisations to draw
    t_draw              = tic;
    fprintf('      sampling from %d conditional realisations ... ', n_paths);
    % generate random weights with Gaussian white noise distribution
    weight_paths        = randn(3*n_spline, n_paths, n_k2, n_k3);
    ik2_conj            = [1 n_k2 : -1 : 2]; % index of conjugate pair for k2
    ik3_conj            = [1 n_k3 : -1 : 2]; % index of conjugate pair for k3
    weight_paths        = 1/2 * (weight_paths + weight_paths(:, :, ik2_conj, ik3_conj)) ...
                        +1i/2 * (weight_paths - weight_paths(:, :, ik2_conj, ik3_conj));
    % weight distribution to match prior
    weight_paths        = pagemtimes(obj.Rij_four_sqrt, weight_paths);
    % reshape to n_spline,3,k2,n_k3,n_paths array of features
    weight_paths        = permute(weight_paths, [1 3 4 2]);% n_spline*3,n_k2,n_k3,n_paths
    weight_paths        = reshape(weight_paths, n_spline, 3, n_k2, n_k3, n_paths);

    % generate a random sample of observations based on these weights
    event_paths         = obj.evaluateWeightsAt(weight_paths, pos); % 3 x P
    event_paths         = reshape(event_paths, eventsize, n_paths);
    % add noise to observations
    % allow for anisotropic noise model
    event_noise         = diag(sqrt(obj.noiseVariance)) * randn(3, eventsize/3 * n_paths);
    event_paths         = event_paths + reshape(event_noise, eventsize, n_paths);

    % apply Matheron udpate rule to generate a sample from the conditional distribution
    % of the weights, given the observations
    event_paths_white   = K_inv * event_paths;
    event_paths_delta   = reshape(event_white - event_paths_white, [3, P, n_paths]);
    % update weights using Matheron update rule
    % Equation (4) from Wilson 
    weight_paths        = weight_paths + obj.weightVector(pos, event_paths_delta);
    fprintf('took %0.3fs\n', toc(t_draw));
    % check convergence of sample paths to mean:
    %fprintf('      relative error in sample mean: %g%%\n', ...
    %    100 * norm(mean(weight_paths,5)-weight_mean,'fro') / norm(weight_mean,'fro'));

    %% evaluate noise
    fprintf('   sampling noise...\n');
    t_noise             = tic;
    % this takes a sample of the realisations of the Gaussian process
    % and compares their values to the observations to infer the noise
    event_interp        = obj.evaluateWeightsAt(weight_paths, pos);% 3,P,n_paths
    event_interp        = reshape(event_interp, eventsize, n_paths);
    event_noise         = event - event_interp;% eventsize x n_paths
    % noise statistics
    event_energy        = mean(event.^2,'all');
    event_noise_energy  = mean(event_noise.^2, 'all');
    event_SNR           = event_energy/event_noise_energy;
    % average noise on each data point over n_paths realisations
    event_noise_var     = mean(event_noise.^2,2);
    event_noise_var     = reshape(event_noise_var, 3, P);
    % update model of noise
    obj.CtY_noise       = obj.CtY_noise + sum(event_noise_var, 2);
    obj.CtC_noise       = obj.CtC_noise + eye(3) * P;
    obj.n_train_noise   = obj.n_train_noise + P;

    fprintf('      mean square signal: %g\n', event_energy);
    fprintf('      mean square noise:  %g\n', event_noise_energy);
    fprintf('      model noise:        %g %g %g\n', obj.noiseVariance);
    fprintf('      estimated SNR:      %.1f dB\n', 10*log10(event_SNR));
    fprintf('      took %0.3fs\n', toc(t_noise));

    %% add un-masked realisations 
    %{
    t_add               = tic;
    fprintf('   adding %d unmasked realisations to sample... ', n_paths);
    
    % first, reshape and change to (n_paths,n_x1*3,n_x2,n_x3) ordering
    weight_paths        = reshape(weight_paths, 3*n_spline, n_k2, n_k3, n_paths);
    weight_paths        = permute(weight_paths, [4 1 2 3]);
    % then evaluate average outer product for each wavenumber
    Rij_train           = pagemtimes(weight_paths, 'ctranspose', weight_paths, 'none') / n_paths;
    Rij_train           = conj(Rij_train);% fix conjugate error
    %compensate for Fourier normalisation
    Rij_train           = Rij_train/(n_k2*n_k3);
    % ensure sample covariance is exactly Hermitian
    Rij_train           = 1/2*(Rij_train + pagectranspose(Rij_train));
    % reshape to match model
    Rij_train           = reshape(Rij_train, [n_spline 3 n_spline 3 n_k2 n_k3]);

    obj.Rij_train_four  = obj.Rij_train_four + Rij_train;
    obj.n_train_hyper   = obj.n_train_hyper + 1;
    fprintf(' took %0.3fs\n', toc(t_add));
    return;
    %}

    %% evaluate on uniform grid 
    fprintf('   adding %d masked realisations to sample... ', n_paths);
    t_add       = tic;
    % (x1g,obj.r2vec,obj.r3vec)
    Phi         = obj.splinebasis(obj.x1vec); % P x n_spline
    % for some reason, orientation of r2 and r3 direction seems to be
    % flipped... unless we apply complex conjugate here...
    ui_four_paths= pagemtimes(full(Phi), conj(weight_paths));
    ui_phys_paths= ifft(ifft(ui_four_paths,[],4),[],3,'symmetric');
    clear ui_four_paths;
    % mask this sample of the process
    mask_x2     = reshape((1:n_k2)<=obj.n_x(2), 1, 1, n_k2, 1);
    mask_x3     = reshape((1:n_k3)<=obj.n_x(3), 1, 1, 1, n_k3);
    ui_phys_paths=ui_phys_paths .* mask_x2 .* mask_x3;
    % fourier transform masked process back
    % note: the ui_phys_paths contains the field sampled on a grid like
    %   [x1m,x2m,x3m]=ndgrid(obj.x1vec,obj.x2vec,obj.x3vec);
    % with padding in the x2 and x3 dimensions
    ui_four_paths= fft(fft(ui_phys_paths,[],3),[],4);
    % check: does this correspond to the data at query points?
    %[x1m,x2m,x3m]=ndgrid(obj.x1vec,obj.x2vec,obj.x3vec);
    %query       = [x1m(:) x2m(:) x3m(:)]';
    %ui_query    = obj.evaluateWeightsAt(weight_paths, query);
    %ui_query    = reshape(ui_query, [3 obj.n_x n_paths]);
    %ui_query    = permute(ui_query, [2 1 3 4 5]);
    %norm(ui_phys_paths(:,:,1:obj.n_x(2),1:obj.n_x(3),:) - ui_query,'fro')

    %% debug: plot conditional realisations
    %{
    for p = 1 : n_paths
        %%
        figure(100);
        clf;
        font_size=28;
        c       = 2;
        scale   = 0.25;
        ix3     = floor(length(obj.x3vec)/2);
        u_field = ui_phys_paths(:,:,1:obj.n_x(2),1:obj.n_x(3),p);
        u_field = permute(u_field, [1 3 4 2]);
        [x1m,x2m]=ndgrid(obj.x1vec,obj.x2vec);
        bg      = u_field(:,:,ix3,c);

        % background
        h = pcolor(obj.x2vec, obj.x1vec, bg);
        set(h,'edgecolor', 'none', 'FaceColor', 'interp');
        hold on;
        % reconstructed vectors
        hvec = quiversc(x2m, x1m, u_field(:,:,ix3,2), u_field(:,:,ix3,1), scale, 'k');
        % data points
        rng = pos(3,:)>obj.x3vec(ix3-1) & pos(3,:) < obj.x3vec(ix3+1);
        plot(pos(2,rng), pos(1,rng), 'ko', 'markerfacecolor', 'k', 'markersize', 8);
        % quiver
        hdata = quiversc(pos(2,rng), pos(1,rng), uprime(2,rng), uprime(1,rng), scale, 'k');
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
        figstr=sprintf('efdc/path%03d.png', p);
        exportgraphics(gcf, figstr, 'ContentType', 'image', 'Resolution', 300);
    end
    %}
    
    %% evaluate outer product of training data 
    % permute to (n_paths,n_x1*3,n_x2,n_x3) order
    ui_four_paths       = reshape(ui_four_paths, 3*n_spline, n_k2, n_k3, n_paths);
    ui_four_paths       = permute(ui_four_paths, [4 1 2 3]);
    % evaluate average outer product under Fourier shift
    Rij_train           = pagemtimes(ui_four_paths, 'ctranspose', ui_four_paths, 'none') / n_paths;
    % reshape back to (n_x1,3,n_x1,3,n_x2,n_x3,n_t)
    Rij_train           = reshape(Rij_train, [obj.n_x(1) 3 obj.n_x(1) 3 obj.n_k2 obj.n_k3 obj.n_tau]);

    %% accumulate outer product
    obj.meanWeightSum   = obj.meanWeightSum + (weight_cond_mean+obj.meanWeight);
    obj.Rij_train_four  = obj.Rij_train_four + Rij_train;
    obj.n_train_hyper   = obj.n_train_hyper + 1;
    fprintf('   took %0.3fs\n', toc(t_add));