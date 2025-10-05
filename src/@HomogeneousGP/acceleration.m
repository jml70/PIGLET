function a_at_X = acceleration(obj, query, weights)
    % acceleration
    %  Evaluate acceleration field at query points from weights
    % Input:
    %  query       (3, Q)  coordinates of query points
    %  weights     (3,T,n_x(1),n_x(2),n_x(3)) double
    %               process weights for each Fourier mode
    %               optionally, there are T different sets of weights
    % Output:
    %  a_at_X      (3,Q,T) array of acceleration at query coordinates for each repeat
    arguments
        obj         (1,1)       HomogeneousGP
        query       (3,:)       double {mustBeReal}
        weights     (3,:,:,:,:) double 
    end
    %% check input sizes
    T = size(weights,2);      % number of repeats
    Q = size(query,2);        % number of query points
    assert(size(weights,3) == obj.n_x1(1), 'size(weights,3) should match length(obj.x1vec)');
    assert(size(weights,4) == obj.n_x1(2), 'size(weights,4) should match length(obj.x2vec)');
    assert(size(weights,5) == obj.n_x1(3), 'size(weights,5) should match length(obj.x3vec)');
    
    %% iterate over realisations
    a_at_X = cell(1,1,T);
    for t = 1 : T
        a_four = obj.accelerationField(weights(:,t,:,:,:));
        a_at_X{1,1,t} = obj.designMatrixProduct(a_four, query); % 3,Q
    end
    a_at_X = cell2mat(a_at_X); % 3,Q,T
end