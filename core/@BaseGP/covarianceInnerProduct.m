function K_y = covarianceInnerProduct(obj, query, input, target, options)
    % covarianceInnerProduct(query, input, target)
    %
    % Evaluate the inner product K(query,input) * target
    % where K(query,input) is the covariance tensor between query and input
    % points, and target is the target value at each of the input points.
    %
    % Input:
    %   query       (:,Q)   spatial(&temporal) coordinates of Q query points
    %   input       (:,P)   spatial(&temporal) coordinates of P input points 
    %   target      (:,P)   target value at each of P input points
    %
    % Optional input arguments:
    %   Approximate   (1,1) logical = false
    %                       if true, use approximate method for evaluating
    % Output:
    %   K_y          (3,Q)   inner product between kernel and input features
    arguments
        obj         (1,1)   BaseGP
        query       (:,:)   
        input       (:,:)
        target      (:,:) 
        options.Approximate (1,1) = false
    end
    % input and query points must be inputDimension
    assert(size(query,1) == obj.inputDimension, 'query must be %d x Q', obj.inputDimension);
    assert(size(input,1) == obj.inputDimension, 'input must be %d x P', obj.inputDimension);
    % sizes of inputs and query points
    P   = size(input,2);
    Q   = size(query,2);
    % velocity must be 3 x P
    assert(size(target,2) == P, 'target must be %d x P', obj.spatialDimension);
    assert(size(target,1) == obj.spatialDimension, 'target must be %d x P', obj.spatialDimension);

    %% formulate the kernel and evaluate inner product
    % this can be quite memory intensive, so we provide a feature to
    % evaluate the inner product in smaller chunks, by using only a subset of the
    % query points at any given time

    maxKernelSize   = 1e7; % maximum size of kernel to evaluate at any one time
    chunkSize       = floor(maxKernelSize / P);
    nChunks         = ceil(Q / chunkSize);
    K_y_ary         = cell(nChunks,1);
    chunk           = 1;
    for q_start = 1:chunkSize:Q
        % evaluate kernel for smaller chunk of query points
        q_end       = min(q_start+chunkSize-1, Q);
        query_chunk = query(:,q_start:q_end);
        K_query_input= obj.covarianceTensor(query_chunk, input, ...
            'Approximate', options.Approximate);
        % inner product with target
        K_y_ary{chunk,1}= sum(K_query_input .* reshape(target, [1 1 3 P]), 4);
        chunk       = chunk + 1;
    end
    K_y             = cell2mat(K_y_ary);
end