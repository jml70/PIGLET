function addTrainingData(obj, pos, input, input_white, K_inv)
    % addTrainingData
    % 
    % adds observations to update the estimate of model hyperparameters 
    % the covariance kernel K_yy is specified implicitly by its inverse
    %   K_yy^-1 = L_inv' * L_inv
    % 
    % Input parameters:
    %   pos         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: spatial coordinates of P(m) points at time tau(m)
    %   vel         (1,M)   cell array, each entry contains:
    %       [3,P(m)] double: whitened input
    %   K_inv       (3*P, 3*P) inverse of covariance kernel K^-1
    arguments
        obj         (1,1)   GPChannelFlowCorrelation
        pos         (1,:)   cell
        input       (:,1)
        input_white (:,1)
        K_inv       (:,:)
    end
    M                   = length(pos);
    assert(M == 1, 'only single time correlation is supported')
    P                   = cellfun(@(x) size(x,2), pos);
    assert(all(cellfun(@(x)ismatrix(x),pos)), 'pos must be a cell array of 3 x P(m) matrices');
    assert(length(input) == sum(3*P), 'input must have 3*sum(P) elements');
    assert(length(input_white) == 3*P, 'input must have 3*sum(P) elements');
    n_spline        = obj.n_basis(1);
    n_k2            = obj.n_k2;
    n_k3            = obj.n_k3;

    %% evaluate whitened event vector
    % convert from cell
    pos                 = pos{1};
    uprime              = reshape(input, 3, P);
    input_size          = length(input);

    %% pre-compute matrix square root
    fprintf('      pre-computing covariance kernel ... ');
    t_sqrt=tic;
    obj.updateKernelStandardDeviation('ForceUpdate', false);
    fprintf('took %0.3fs\n', toc(t_sqrt));

    %% get conditional mean realisation
    weight_cond_mean    = obj.weightVector(pos, reshape(input_white, [3 P]));
    
    %% generate realisations of process on conditional paths
    % we use the Matheron update rule from Wilson (2021) to generate a set
    % of realisations of the flow field which are consistent with the
    % observations, drawn from a Gaussian distribution following the prior
    n_paths             = 3*n_spline; % number of realisations to draw
    t_draw              = tic;
    fprintf('      sampling from %d conditional realisations ...\n', n_paths);

    if n_paths == 1
        % if we use only a single path, draw it from sample mean
        weight_paths        = weight_cond_mean;
    else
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
        event_paths         = reshape(event_paths, input_size, n_paths);
        % add noise to observations
        % allow for anisotropic noise model
        input_noise         = diag(sqrt(obj.noiseVariance)) * randn(3, input_size/3 * n_paths);
        event_paths         = event_paths + reshape(input_noise, input_size, n_paths);
    
        % apply Matheron udpate rule to generate a sample from the conditional distribution
        % of the weights, given the observations
        event_paths_white   = K_inv * event_paths;
        event_paths_delta   = reshape(input_white - event_paths_white, [3, P, n_paths]);
        % update weights using Matheron update rule
        % Equation (4) from Wilson 
        weight_paths        = weight_paths + obj.weightVector(pos, event_paths_delta);

        % check convergence of sample paths to mean:
        fprintf('      relative error in sample mean: %g%%\n', ...
            100 * norm(mean(weight_paths,5)-weight_cond_mean,'fro') / norm(weight_cond_mean,'fro'));
    end

    %% evaluate noise on conditional paths
    % this takes a sample of the realisations of the Gaussian process
    % and compares their values to the observations to infer the noise
    input_interp        = obj.evaluateWeightsAt(weight_paths, pos);% 3,P,n_paths
    input_interp        = reshape(input_interp, input_size, n_paths);
    input_noise         = input - input_interp;% eventsize x n_paths
    % noise statistics
    input_energy        = mean(input.^2,'all');
    input_noise_energy  = mean(input_noise.^2, 'all');
    input_SNR           = input_energy/input_noise_energy;
    % average noise on each data point over n_paths realisations
    input_noise_var     = mean(input_noise.^2,2);
    input_noise_var     = reshape(input_noise_var, 3, P);
    % update model of noise
    obj.CtY_noise       = obj.CtY_noise + sum(input_noise_var, 2);
    obj.CtC_noise       = obj.CtC_noise + eye(3) * P;
    obj.n_train_noise   = obj.n_train_noise + P;

    fprintf('      mean square signal: %g\n', input_energy);
    fprintf('      mean square noise:  %g %g %g\n', mean(input_noise_var,2));
    fprintf('      model noise:        %g %g %g\n', obj.noiseVariance);
    fprintf('      estimated SNR:      %.1f dB\n', 10*log10(input_SNR));
    fprintf('      sampling conditional paths took %0.3fs\n', toc(t_draw));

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
    if obj.MaskInducingPoints
        mask_x2         = reshape((1:n_k2)<=obj.n_x(2), 1, 1, n_k2, 1);
        mask_x3         = reshape((1:n_k3)<=obj.n_x(3), 1, 1, 1, n_k3);
    else
        % if disabled, do not mask inducing points
        mask_x2         = true(1,1,n_k2,1);
        mask_x3         = true(1,1,1,n_k3);
    end
    ui_phys_paths       = ui_phys_paths .* mask_x2 .* mask_x3;
    % fourier transform masked process back
    % note: the ui_phys_paths contains the field sampled on a grid like
    %   [x1m,x2m,x3m]=ndgrid(obj.x1vec,obj.x2vec,obj.x3vec);
    % with padding in the x2 and x3 dimensions
    ui_four_paths       = fft(fft(ui_phys_paths,[],3),[],4);
    % find weights which bias training data
    rho_x2_four         = fft(mask_x2(:)', obj.n_k2, 2);
    rho_x3_four         = fft(mask_x3(:)', obj.n_k3, 2);
    obj.rho_train_x2    = ifft(abs(rho_x2_four).^2, 'symmetric');
    obj.rho_train_x3    = ifft(abs(rho_x3_four).^2, 'symmetric');
    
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
        scale   = 0.1;
        ix3     = floor(length(obj.x3vec)/2);
        u_field = ui_phys_paths(:,:,mask_x2(:),mask_x3(:),p);
        u_field = permute(u_field, [1 3 4 2]);
        x1      = obj.x1vec;
        x2      = obj.r2vec(mask_x2(:))-obj.r2vec(1);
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
        plot(pos(2,rng), pos(1,rng), 'ko', 'markerfacecolor', 'k', 'markersize', 8);
        % quiver
        hdata = quiversc(pos(2,rng), pos(1,rng), uprime(2,rng), uprime(1,rng), scale, 'k');
        set([hdata hvec],'linewidth',1.5)
        
        axis equal tight xy;
        cb=colorbar;
        cmap=flip(brewermap(64,'RdBu'));
        caxis([-1 1]*150)
        colormap(cmap);
        %ylim(obj.x1vec([1 end]));
        %xlim(obj.x2vec([1 end]));
        title(cb,'$u/U_b$', 'interpreter', 'latex', 'fontsize', font_size);
        set(cb,'TickLabelInterpreter','latex','fontsize',font_size);
    
        ylabel('$x_2/h$', 'interpreter', 'latex', 'fontsize', font_size);
        xlabel('$x_1/h$', 'interpreter', 'latex', 'fontsize', font_size);
        title(sprintf('Monte Carlo Sample %d',p), 'interpreter', 'latex', 'fontsize', font_size);
        set(gca,'TickLabelInterpreter','latex','fontsize',font_size);
        set(gcf,'color','w');
        drawnow;
        figstr=sprintf('efdc/path%03d.png', p);
        %exportgraphics(gcf, figstr, 'ContentType', 'image', 'Resolution', 300);
        %pause(1)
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

    % profile of conditional variance
    uiuj_profile        = zeros(obj.n_basis(1), 3, 3);
    for i = 1 : 3
        for j = 1 : 3
            ui = ui_phys_paths(:, i, 1:obj.n_x(2), 1:obj.n_x(3));
            uj = ui_phys_paths(:, j, 1:obj.n_x(2), 1:obj.n_x(3));
            uiuj_profile(:,i,j) = mean(ui.*uj,[3 4]);
        end
    end
    obj.uiuj_train      = obj.uiuj_train + uiuj_profile;
    fprintf('   took %0.3fs\n', toc(t_add));
