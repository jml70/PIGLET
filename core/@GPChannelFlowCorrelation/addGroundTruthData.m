function addGroundTruthData(obj, u_recon, u_ref)
    % addGroundTruthData(xp, u_field)
    % adds velocity field training data to build a two point correlation function
    % between ground truth and reconstructed velocity fields
    % 
    % correlation is built from the (masked) two-point correlation between
    % velocity fields
    % 
    % Input:
    %   u_recon (n_x1,n_x2,n_x3,3,n_t) reconstructed velocity field 
    %           sampled on regular grid
    %           grid in space/time is defined by
    %              (obj.x1vec, obj.x2vec, obj.x3vec, obj.tau)
    %   u_ref   (n_x1,n_x2,n_x3,3,n_t) reference velocity field 
    %           
    arguments
        obj     (1,1)           GPChannelFlowCorrelation
        u_recon (:,:,:,3,:)
        u_ref   (:,:,:,3,:)
    end
    M       = obj.featureDimension;
    assert(M == 1, 'ChannelFlowCorrelation.addTrainingData only implemented for M=1');
    assert(size(u_recon, 1) == obj.n_x(1), 'size(u_recon,1) must match length(obj.x1vec)')
    assert(size(u_recon, 2) == obj.n_x(2), 'size(u_recon,2) must match length(obj.x2vec)')
    assert(size(u_recon, 3) == obj.n_x(3), 'size(u_recon,3) must match length(obj.x3vec)')
    assert(size(u_recon, 5) == obj.n_tau , 'size(u_recon,5) must match length(obj.tau)')
    assert(size(u_ref  , 1) == obj.n_x(1), 'size(u_ref,1) must match length(obj.x1vec)')
    assert(size(u_ref  , 2) == obj.n_x(2), 'size(u_ref,2) must match length(obj.x2vec)')
    assert(size(u_ref  , 3) == obj.n_x(3), 'size(u_ref,3) must match length(obj.x3vec)')
    assert(size(u_ref  , 5) == obj.n_tau , 'size(u_ref,5) must match length(obj.tau)')
    
    %% evaluate velocity fluctuation
    % mean velocity profile at each x1
    [~,U_profile]       = obj.reynolds([1;0;0] * obj.x1vec, zeros(3,obj.n_x(1)));
    U_profile           = permute(U_profile, [2 3 4 1]);
    % subtract mean flow
    u_recon             = u_recon - U_profile;
    u_ref               = u_ref   - U_profile;

    %% evaluate outer product of training data 
    % permute reconstruction to (1,n_x1*3,n_x2,n_x3,n_t) order
    u_recon             = permute(u_recon, [1 4 2 3 5]);
    u_recon             = reshape(u_recon, [1, 3*obj.n_x(1), obj.n_x(2), obj.n_x(3), obj.n_tau]);
    % permute reference to (n_x1*3,1,n_x2,n_x3,n_t) order
    u_ref               = permute(u_ref  , [1 4 2 3 5]);
    u_ref               = reshape(u_ref  , [3*obj.n_x(1), 1, obj.n_x(2), obj.n_x(3), obj.n_tau]);
    % in-place padded fourier transform
    u_recon             = fft(fft(u_recon, obj.n_k3, 4), obj.n_k2, 3);
    u_ref               = fft(fft(u_ref  , obj.n_k3, 4), obj.n_k2, 3);
    % evaluate inner product under Fourier shift
    Rij_xcorr           = conj(u_ref) .* u_recon;
    % reshape back to (n_x1,3,n_x1,3,n_x2,n_x3,n_t)
    Rij_xcorr           = reshape(Rij_xcorr, [obj.n_x(1) 3 obj.n_x(1) 3 obj.n_k2 obj.n_k3 obj.n_tau]);

    %% accumulate outer product
    obj.Rij_xcorr_four  = obj.Rij_xcorr_four + Rij_xcorr;
    obj.n_xcorr         = obj.n_xcorr + 1;
end
