function R_dot_w = covarianceInnerProduct(obj, xP, xQ, wQ, options)
    % covarianceInnerProduct(xP, xQ, wQ)
    %
    % Evaluate the inner product of the covariance tensor 
    % R(xP,xQ) 
    % with the targets wQ at locations xQ
    % Input:
    %   xP  (:,P)   spatial(&temporal) coordinates at which to evaluate covariance
    %   xQ  (:,Q)   spatial(&temporal) coordinates at which to evaluate targets
    %   wQ  (3,Q,T) targets sampled at each of Q points
    % Output:
    %   RQ  (3,P,T) inner product between R(xP,xQ) and wQ
    arguments
        obj     (1,1)   ChannelGP
        xP      (:,:)   double
        xQ      (:,:)   double
        wQ      (3,:,:)   double
        options.Approximate (1,1) logical = false % optional argument for consistency with superclass, ignored
    end
    %% check input dimensions
    D   = obj.inputDimension; % input dimension
    P   = size(xP,2);
    Q   = size(xQ,2);
    T   = size(wQ,3);
    assert(size(xP,1) == D, 'xP must be of size (%d,:)', D);
    assert(size(xQ,1) == D, 'xQ must be of size (%d,:)', D);
    assert(size(wQ,2) == Q, 'wQ must be of size (3,%d,:)', Q);

    %% query feature vector
    chunksize   = feature('numcores')*16; % maximum size for chunks
    n_chunks    = ceil(T/chunksize);
    R_dot_w     = cell(1,1,n_chunks);
    for t0 = 1 : chunksize : T
        t1          = min(T, t0 + chunksize-1);
        chunk       = ceil(t0/chunksize);
        weights     = obj.weightVector(xQ, wQ(:,:,t0:t1));
        R_dot_w{1,1,chunk} = obj.evaluateWeightsAt(weights, xP);
    end
    R_dot_w     = cell2mat(R_dot_w);
