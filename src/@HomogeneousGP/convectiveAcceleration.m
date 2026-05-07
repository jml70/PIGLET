function [a_at_X, gradphi] = convectiveAcceleration(obj, query, u_four, t_at_X)
    % convectiveAcceleration
    %  Evaluate convective acceleration field at query points from weights
    %  (Fourier coefficients) of the velocity field.
    %
    %  optionally, also compute the gradient of
    %   phi = sum(a_at_X .* t_at_X, 'all)
    %  which is the inner product between the acceleration, sampled on the tracers,
    %  and the test function, sampled on the tracers. 
    %
    % Input:
    %  query       (3, Q)  coordinates of query points
    %  u_four      (3,T,:,:,:) double
    %               process weights for each Fourier mode
    %               optionally, there are T different sets of weights
    %  t_at_X (3,Q,T) double, optional
    % Output:
    %  a_at_X      (3,Q,T) array of acceleration at query coordinates for each repeat
    %  gradphi     (3,T,:,:,:) double, optional
    %               gradient of phi with respect to process weights
    arguments
        obj         (1,1)       HomogeneousGP
        query       (3,:)       double {mustBeReal}
        u_four      (3,:,:,:,:) double 
        t_at_X (3,:,:) double = [] % optional test function for computing gradient
    end

    %% check input sizes
    T       = size(u_four,2);      % number of repeats
    Q       = size(query,2);        % number of query points
    if nargout > 1
        assert(~isempty(t_at_X), 't_at_X must be provided to compute gradphi');
        assert(size(t_at_X,2) == Q && size(t_at_X,3) == T, ...
            'size of t_at_X should be (3,%d,%d)', Q, T);
    end

    %% ensure conjugate symmetry
    ik1p    = [1 obj.n_x(1):-1:2];
    ik2p    = [1 obj.n_x(2):-1:2];
    ik3p    = [1 obj.n_x(3):-1:2];
    u_four  = 0.5*(u_four + conj(u_four(:,:,ik1p,ik2p,ik3p)));
    
    %% iterate over realisations
    a_at_X  = zeros(3, Q, T); % preallocate output array for acceleration at query points
    gradphi = zeros(3, T, obj.n_x(1), obj.n_x(2), obj.n_x(3)); % preallocate output array for gradient of phi

    for t = 1 : T
        if nargout < 2
            % only compute acceleration field at query points
            a_four              = obj.convectiveAccelerationField(u_four(:,t,:,:,:));
            a_at_X(:, :, t)     = obj.designMatrixProduct(a_four, query); % 3,Q
        else
            % compute nufft of test function at query points
            t_four              = obj.designMatrixTranspose(query, t_at_X(:,:,t));
            % compute acceleration field at query points, and gradient of phi
            [a_four, gradphi_t] = obj.convectiveAccelerationField(u_four(:,t,:,:,:), t_four);
            a_at_X(:, :, t)     = obj.designMatrixProduct(a_four, query); % 3,Q
            gradphi(:,t,:,:,:)  = (gradphi_t);% permute(gradphi_t, [1 5 2 3 4]); % 3,1,n1,n2,n3
        end
        clear a_four gradphi_t; % clear large intermediate variables to save memory
    end
end