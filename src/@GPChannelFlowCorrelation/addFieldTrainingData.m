function addFieldTrainingData(obj, u_field)
    % addFieldTrainingData(xp, u_field)
    % adds velocity field training data to build a two point correlation function
    % 
    % correlation is built from the (masked) two-point correlation between
    % velocity fields
    % 
    % Input:
    %   u_field (n_x1,n_x2,n_x3,3,n_t) velocity field sampled on regular grid
    %           grid in space/time is defined by
    %              (obj.x1vec, obj.x2vec, obj.x3vec, obj.tau)
    %           
    arguments
        obj     (1,1)           GPChannelFlowCorrelation
        u_field (:,:,:,3,:)
    end
    M       = obj.featureDimension;
    assert(M == 1, 'ChannelFlowCorrelation.addTrainingData only implemented for M=1');
    assert(size(u_field, 1) == obj.n_x(1), 'size(u_field,1) must match length(obj.x1vec)')
    assert(size(u_field, 2) == obj.n_x(2), 'size(u_field,2) must match length(obj.x2vec)')
    assert(size(u_field, 3) == obj.n_x(3), 'size(u_field,3) must match length(obj.x3vec)')
    assert(size(u_field, 5) == obj.n_tau, 'size(u_field,5) must match length(obj.tau)')
    
    %% evaluate velocity fluctuation
    % mean velocity profile at each x1
    [~,U_profile]       = obj.reynolds([1;0;0] * obj.x1vec, zeros(3,obj.n_x(1)));
    U_profile           = permute(U_profile, [2 3 4 1]);
    % subtract mean flow
    u_field             = u_field - U_profile;

    %% evaluate outer product of training data 
    % permute to (n_x1*3,1,n_x2,n_x3,n_t) order
    u_field             = permute(u_field, [1 4 2 3 5]);
    u_field             = reshape(u_field, [3*obj.n_x(1), 1, obj.n_x(2), obj.n_x(3), obj.n_tau]);
    % padded fourier transform
    u_four              = fft(fft(u_field, obj.n_k3, 4), obj.n_k2, 3);
    % evaluate inner product under Fourier shift
    Rij_train           = conj(u_four) .* permute(u_four, [2 1 3 4 5]);
    % reshape back to (n_x1,3,n_x1,3,n_x2,n_x3,n_t)
    Rij_train           = reshape(Rij_train, [obj.n_x(1) 3 obj.n_x(1) 3 obj.n_k2 obj.n_k3 obj.n_tau]);

    %% accumulate outer product
    obj.Rij_train_four  = obj.Rij_train_four + Rij_train;
    obj.n_train_hyper   = obj.n_train_hyper + 1;
end
