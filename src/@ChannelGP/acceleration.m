function a_at_X = acceleration(obj, query, weights)
    % acceleration
    %  Evaluate acceleration field at query points from weights
    % Input:
    %  query       (3, Q)  coordinates of query points
    %   weights (obj.n_basis,3,obj.n_k2,obj.n_k3,T) 
    %       weights describing the velocity field, 
    %       e.g. as used for designMatrixProduct
    % Output:
    %  a_at_X      (3,Q,T) array of acceleration at query coordinates for each repeat
    arguments
        obj         (1,1)       ChannelGP
        query       (3,:)       double {mustBeReal}
        weights     (:,3,:,:,:) double 
    end
    %% check input sizes
    T = size(weights,5);      % number of repeats
    Q = size(query,2);        % number of query points
    
    %% iterate over realisations
    a_at_X = cell(1,1,T);
    for t = 1 : T
        a_weights       = obj.accelerationField(weights(:,:,:,:,t)); % n_spline,3,n_k2,n_k3
        a_at_X{1,1,t}   = obj.designMatrixProduct(a_weights, query); % 3,Q
    end
    a_at_X = cell2mat(a_at_X); % 3,Q,T
end