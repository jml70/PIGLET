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
    assert(size(K_U, 1) == length(event), 'kernel eigenvectors must be 3*size(pos{1},1)')
    % evaluate whitened event by projecting onto POD mode and
    % normalising by standard deviation
    K_sigma_vec         = diag(K_S);
    assert(all(K_sigma_vec>0), 'kernel eigenvalues must be positive');
    % solve K * event_white = event
    % U*S*U' * event_white = event
    % event_white = U*inv(S)*U' * event
    event_white         = K_U * (K_S \ (K_U' * event));

    %% evaluate noise
    % this evaluates inner product between covariance of data
    % (without noise model) and whitened event. ideally, we should have
    %   K*event_white = event
    % but the presence of noise and clipping means this is not so
    event_interp        = (K-K_noise) * event_white;
    event_noise         = event - event_interp;
    % noise statistics
    event_energy        = mean(event.^2);
    event_noise_energy  = mean(event_noise.^2);
    event_SNR           = event_energy/event_noise_energy;
    % reshape
    event               = reshape(event, 3, []);
    event_noise         = reshape(event_noise, 3, []);
    event_white         = reshape(event_white, 3, []);

    fprintf('   mean square signal: %g\n', event_energy);
    fprintf('   mean square noise:  %g\n', event_noise_energy);
    fprintf('   model noise:        %g\n', obj.noiseVariance);
    fprintf('   estimated SNR:      %.1f dB\n', 10*log10(event_SNR));

    %% update model of noise
    obj.CtY_noise       = obj.CtY_noise + sum(event_noise.^2, 2);
    obj.CtC_noise       = obj.CtC_noise + eye(3) * P;
    obj.n_train_noise   = obj.n_train_noise + P;

    %% find conditional mean of weights given the observation
    weight_mean         = obj.featureVector(pos, event_white);

    %% find conditional variance of weights given the observation
    K_inv               = K_U * diag(1./K_sigma_vec) * K_U';
    K_inv               = 1/2*(K_inv+K_inv');% ensure Hermitian
    Phi_spline          = obj.splinebasis(pos(1,:),0)';% n_spline x P
    Phi_spline          = sparse(Phi_spline);
    Rij_train_four      = obj.Rij_train_four;
    Rij_four            = obj.Rij_four;
    % complex conjugate wavenumber pairs
    ik2_pair            = knnsearch(obj.k2vec(:), -obj.k2vec(:));
    ik3_pair            = knnsearch(obj.k3vec(:), -obj.k3vec(:));
    k2vec               = obj.k2vec;
    k3vec               = obj.k3vec;

    unconditional_energy= 0;
    conditional_energy  = 0;

    for ik2 = 1 : ceil(n_k2/2)
        parfor ik3 = 1 : n_k3
            %% evaluate mixed spline/fourier basis
            %{
            Phi_four_x2 = exp(-1i * k2vec(ik2) * pos(2,:))/(n_k2); % 1xP
            Phi_four_x3 = exp(-1i * k3vec(ik3) * pos(3,:))/(n_k3); % 1xP
            Phi         = Phi_spline .* Phi_four_x2 .* Phi_four_x3;
            Phi3        = blkdiag(Phi,Phi,Phi);

            %% get current estimate of covariance
            Hk_0        = Rij_four(:,:,:,:,ik2,ik3);
            Hk_0        = reshape(Hk_0, 3*n_spline,3*n_spline);
            Hk_0        = 1/2*(Hk_0+Hk_0');% ensure Hermitian symmetry
            
            %% evaluate inner product with kernel
            % Sigma_k = H_k - H_k Phi * K^-1 * Phi' * H_k'
            PhiKPhi     = Phi3 * K_inv * Phi3';
            Sigma_k     = Hk_0 - Hk_0 * PhiKPhi * Hk_0';
            mu_k        = reshape(weight_mean(:,:,ik2,ik3), 3*n_spline, 1);
            ww_k        = Sigma_k + mu_k*mu_k'/(n_k2*n_k3);
            %}
            mu_k        = reshape(weight_mean(:,:,ik2,ik3), 3*n_spline, 1);
            ww_k        = mu_k*mu_k'/(n_k2*n_k3);
            % enforce Hermitian symmery
            ww_k        = 1/2*(ww_k+ww_k');

            %% evaluate conditional variance
            %unconditional_energy = unconditional_energy + real(trace(Hk_0));
            %conditional_energy   = conditional_energy   + real(trace(Sigma_k));
        
            %% update training data for this wavenumber
            Rij_train_four(:,:,:,:,ik2,ik3) = ...
                Rij_train_four(:,:,:,:,ik2,ik3) ...
                + reshape(ww_k, [n_spline 3 n_spline 3]);
        end

        %% update conjugate wavenumber pair
        for ik3 = 1 : n_k3
            Rij_train_four(:,:,:,:,ik2_pair(ik2),ik3_pair(ik3)) = ...
                conj(Rij_train_four(:,:,:,:,ik2,ik3));
        end 
        fprintf('k2=%d, %0.3f s\n', ik2, toc);
    end
    fprintf('these observations leave %6.2f%% of the signal energy unexplained\n', conditional_energy/unconditional_energy*100);
    % update training data
    obj.Rij_train_four= Rij_train_four;
    obj.n_train_hyper = obj.n_train_hyper + 1;

        

    