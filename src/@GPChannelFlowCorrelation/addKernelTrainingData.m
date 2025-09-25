function addKernelTrainingData(obj, u_field, pos, vel, err)
    % add training data to build velocity covariance and noise kernels
    % 
    % correlation is built from the (masked) two-point correlation between
    % velocity fields, as well as estimates of the noise on the input data
    % 
    % Input:
    %   u_field (n_x1,n_x2,n_x3,3,n_t) velocity field sampled on regular grid
    %           grid in space/time is defined by
    %              (obj.x1vec, obj.x2vec, obj.x3vec, obj.tau)
    %   pos     (1,M)   position of scattered input data used for reconstruction
    %   vel     (1,M)   velocity of scattered input data used for reconstruction
    %   err     (1,M)   estimated error in scattered input data
    %           
    arguments
        obj     (1,1)           GPChannelFlowCorrelation
        u_field (:,:,:,3,:)
        pos     (1,:)       cell
        vel     (1,:)       cell
        err     (1,:)       cell
    end

    obj.addFieldTrainingData(u_field);
    obj.addNoiseTrainingData(pos, err);
end