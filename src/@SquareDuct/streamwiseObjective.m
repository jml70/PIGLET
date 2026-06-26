function [f,g] = streamwiseObjective(obj, x, pos, vel, RegularisationFactor)
    % streamwiseObjective   
    % Objective function for fitting mean flow in square duct
    % The objective function is the mean squared error between the predicted and true streamwise velocity at the training data points.
    %
    % Input:
    %   x       (n_basis*n_modes,1) vector of weights for basis splines for streamwise velocity field
    %   pos     (1,T) cell with (3,N) positions of N training data points at T time steps
    %   vel     (1,T) cell with (3,N) velocities of N training data points at T time steps
    %   weights (1,T) optional weights for training data points, if empty, all data points are weighted equally
    %
    % Output:
    %   f       (1,1) sum of squares residual between mean flow model and training data
    %   g       (n_basis*n_modes,1) gradient of objective function with respect to weights x
    arguments
        obj     (1,1)   SquareDuct
        x       (:,1)   
        pos     (1,:)   cell
        vel     (1,:)   cell
        RegularisationFactor (:,:)  = [] 
    end

    T       = length(pos); % number of time steps
    X       = reshape(x, obj.n_basis, []);
    M       = size(X, 2); % number of modes
    if isempty(RegularisationFactor)
        RegularisationFactor = zeros(obj.n_basis);
    end
    assert(size(RegularisationFactor,1) == obj.n_basis && size(RegularisationFactor,2) == obj.n_basis, 'Regularisation matrix must be %d x %d', obj.n_basis*[1 1])
    assert(length(vel) == T, 'vel must have the same length as pos');

    %% accumulate objective and its gradient over all time steps
    f       = 0; % initialize objective function value
    g       = 0; % initialise gradient value
    for t = 1 : T
        % extract positions and velocities of training data points at time step t
        y_n         = pos{t}(2,:);
        z_n         = pos{t}(3,:);
        u_n         = vel{t}(1,:)'; % N, 1
        N           = length(y_n);
        % evaluate basis splines at training data points
        Phi0_y      = obj.splinebasis(y_n); % N, n_basis
        Phi0_z      = obj.splinebasis(z_n); % N, n_basis
        % evaluate model and its residual at training data points
        Phi0_y_X    = Phi0_y * X;  % N, M
        Phi0_z_X    = Phi0_z * X;  % N, M
        U_model     = sum(Phi0_y_X .* Phi0_z_X, 2); % N, 1
        eps_n       = U_model - u_n; % N, 1
        f_t         = sum(eps_n.^2); % accumulate objective function value
        f           = f + f_t / N;
        % compute gradient of objective function with respect to weights x
        g_t         = 2 * Phi0_z' * (eps_n.*Phi0_y_X) ...
                    + 2 * Phi0_y' * (eps_n.*Phi0_z_X);
        g           = g + g_t / N;
    end
    
    %% add regularisation
    for m = 1 : M
        f       = f + X(:,m)' * RegularisationFactor * X(:,m);
        g(:,m)  = g(:,m) + (RegularisationFactor+RegularisationFactor') * X(:,m);
    end

    %% reshape gradient to vector form
    g = g(:); 
end
    