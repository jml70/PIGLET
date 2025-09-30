function addTrainingData(obj, pos, uprime, K_inv)
    % addTrainingData
    % 
    % adds observations to update the estimate of model hyperparameters 
    % the covariance kernel K_yy is specified implicitly by its inverse
    % 
    % Input parameters:
    %   pos         (3,P)   spatial coordinates of P points
    %   vel         (3,P)   velocity *fluctuation* vector at these points
    %   K_inv       (3*P, 3*P) inverse of covariance kernel K^-1
    arguments
        obj         (1,1)   ChannelGP
        pos         (3,:)   
        uprime      (3,:)
        K_inv       (:,:)
    end
    assert(obj.timeDimension == false, 'only single time correlation is supported')
    P                   = size(pos,2);
    assert(size(uprime,2) == P, 'uprime must have size (3,%d)', P);
    assert(size(K_inv,1) == 3*P && size(K_inv,2) == 3*P, 'K_inv must have size (%d,%d)', 3*P, 3*P);
    n_spline        = obj.n_basis(1);
    n_k2            = obj.n_k2;
    n_k3            = obj.n_k3;

    %% define input vector
    input           = uprime(:);
    input_size      = numel(input);

    %% generate realisations of process on conditional paths
    % we use the Matheron update rule from Wilson (2021) to generate a set
    % of realisations of the flow field which are consistent with the
    % observations, drawn from a Gaussian distribution following the prior
    n_paths         = obj.n_train_paths; % number of realisations to draw
    t_draw          = tic;
    fprintf('      sampling from %d conditional realisations ...\n', n_paths);
    if n_paths <= 1
        % if we use only a single path, draw it from sample mean
        [~,weight_cond_mean] = obj.generateConditionalPaths(pos, uprime, K_inv, 0);
        weight_paths        = weight_cond_mean;
    else
        % draw multiple paths
        [weight_paths, weight_cond_mean] = obj.generateConditionalPaths(pos, uprime, K_inv, n_paths);
        % check convergence of sample paths to mean:
        fprintf('      relative error in sample mean: %g%%\n', ...
            100 * norm(mean(weight_paths,5)-weight_cond_mean,'fro') / norm(weight_cond_mean,'fro'));
    end

    %% evaluate noise on conditional paths
    % this takes a sample of the realisations of the Gaussian process
    % and compares their values to the observations to infer the noise
    input_interp        = obj.evaluateWeightsAt(weight_paths, pos);% 3,P,n_paths
    input_interp        = reshape(input_interp, input_size, n_paths);
    input_noise         = input - input_interp;% 3P x n_paths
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
    Phi                 = obj.splinebasis(obj.x1vec); % P x n_spline
    % for some reason, orientation of r2 and r3 direction seems to be
    % flipped... unless we apply complex conjugate here...
    ui_four_paths       = pagemtimes(full(Phi), conj(weight_paths));
    ui_phys_paths       = ifft(ifft(ui_four_paths,[],4),[],3,'symmetric');
    clear ui_four_paths;
    % check: does this correspond to the data at query points?
    %[x1m,x2m,x3m]=ndgrid(obj.x1vec,obj.x2vec,obj.x3vec);
    %query       = [x1m(:) x2m(:) x3m(:)]';
    %ui_query    = obj.evaluateWeightsAt(weight_paths, query);
    %ui_query    = reshape(ui_query, [3 obj.n_x n_paths]);
    %ui_query    = permute(ui_query, [2 1 3 4 5]);
    %norm(ui_phys_paths(:,:,1:obj.n_x(2),1:obj.n_x(3),:) - ui_query,'fro')
    
    %% add to training data
    obj.addFieldTrainingData(ui_phys_paths);

    %% accumulate mean weights
    obj.meanWeightSum   = obj.meanWeightSum + (weight_cond_mean+obj.meanWeight);
    obj.nWeightSum      = obj.nWeightSum + 1;

    %% debug: plot conditional realisations
    return;
    for p = 1 : n_paths
        %%
        figure(100);
        clf;
        font_size=28;
        c       = 2;
        scale   = .4;
        ix3     = floor(length(obj.x3vec)/2);
        u_field = ui_phys_paths(:,:,:,:,p);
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
        hdata = quiversc(pos(2,rng), pos(1,rng), uprime(2,rng), uprime(1,rng), scale, 'r');
        set([hdata hvec],'linewidth',1.5)
        
        axis equal tight xy;
        cb=colorbar;
        cmap=flip(brewermap(64,'RdBu'));
        caxis([-1 1]*1)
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
