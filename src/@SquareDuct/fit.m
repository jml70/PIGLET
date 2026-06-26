function fit(obj, pos, vel, options)
    % fit   Fit mean flow using basis splines
    % The mean flow is fitted using basis splines, using a velocity-streamfunction formulation.
    % The streamfunction is fitted to the in-plane velocity components, and the streamwise velocity is fitted separately.
    %
    % Input:
    %   pos     (1,T) cell with (3,N) positions of N training data points at T time steps
    %   vel     (1,T) cell with (3,N) velocities of N training data points at T time steps
    % Optional input arguments
    arguments
        obj     (1,1)       SquareDuct
        pos     (1,:)       cell
        vel     (1,:)       cell
        options.Modes (1,1) double {mustBePositive} = obj.n_modes
        options.MaxIterations (1,1) double {mustBePositive} = 1000
        options.RegularisationStrength (1,1) {mustBeNonnegative} = 0 % optional regularisation term
    end

    %% sanity check input
    T       = length(pos); % number of time steps
    assert(length(vel) == T, 'pos and vel must have the same length');
    for t = 1 : T
        assert(size(pos{t},1) == 3, 'pos{%d} must have size (3,N)', t);
        assert(size(vel{t},1) == 3, 'vel{%d} must have size (3,N)', t);
    end

    %% update number of modes to fit
    obj.n_modes = options.Modes;

    %% create regularisation term
    % integral over half height of duct using rectangle rule
    %
    % Gamma = h^3 \int_{0}^{h} Phi''(y) XX^T Phi''^T(y) dy
    Gamma = 0;
    h     = obj.knots(end) - obj.knots(1);
    for k = 1 : obj.n_knots - 1
        x0          = obj.knots(k  );
        x1          = obj.knots(k+1);
        Phi2_knot   = obj.splinebasis((x1+x0)/2, 2); % 1 x n_basis
        Gamma       = Gamma + Phi2_knot'*Phi2_knot * (x1-x0) * h^3; % render dimensionless with h
    end
    Gamma = Gamma * options.RegularisationStrength;
    
    %% fit streamwise velocity
    % objective function
    objective   = @(x) obj.streamwiseObjective(x, pos, vel, Gamma);
    % construct the constraints
    %  Phi_0(0) * X(:,j) = 0 for all j => no slip on y=z=0
    %  Phi_1(h) * X(:,j) = 0 for all j => symmetry on y=z=h
    Phi0_0      = obj.splinebasis(0, 0); % Phi(0), 1 x n_basis
    Phi1_h      = obj.splinebasis(obj.h, 1); % Phi'(h), 1 x n_basis
    Aeq_0       = repelem({Phi0_0}, obj.n_modes);
    Aeq_0       = blkdiag(Aeq_0{:});
    Aeq_h       = repelem({Phi1_h}, obj.n_modes);
    Aeq_h       = blkdiag(Aeq_h{:});
    Aeq         = full([Aeq_0; Aeq_h]);
    beq         = zeros(size(Aeq,1),1);

    rng(1);
    UWeights0   = randn(obj.n_basis*obj.n_modes, 1); % random guess for since X=0 is a stationary point for streamwise objective
    opts        = optimoptions('fmincon', ...
        'Display', 'iter', ...
        'SpecifyObjectiveGradient', true, ...
        'MaxIterations', options.MaxIterations, ...
        'OptimalityTolerance', 1e-6);
    [UWeights,res,flag,info] = fmincon(objective, UWeights0, [], [], Aeq, beq, [], [], [], opts);

    obj.UWeights= reshape(UWeights, [obj.n_basis, obj.n_modes]);
    % report
    fprintf('Optimization finished with flag %d after %d iterations, final objective value = %e\n', flag, info.iterations, res);
    disp(info);

    %% fit streamfunction to in-plane velocity components
    obj.PhiWeights=zeros(obj.n_basis, 2);
    %{
    objective   = @(Phi) obj.streamfunctionObjective(Phi, pos, vel);
        % construct the constraints
    %  Phi_1(0) * X(:,j) = 0 for all j => no slip on y=z=0
    %  Phi_0(h) * X(:,j) = 0 for all j => symmetry on y=z=h
    Phi0_h      = obj.splinebasis(obj.h, 0); % Phi(0), 1 x n_basis
    Phi1_0      = obj.splinebasis(0, 1); % Phi'(h), 1 x n_basis
    Aeq_0       = repelem({Phi0_h}, 2);
    Aeq_0       = blkdiag(Aeq_0{:});
    Aeq_h       = repelem({Phi1_0}, 2);
    Aeq_h       = blkdiag(Aeq_h{:});
    Aeq         = full([Aeq_0;]);
    beq         = zeros(size(Aeq,1),1);

    PhiWeights0 = randn(2*obj.n_basis,1); % random initial guess since X0=0 is a stationary point for streamfunction objective
    [PhiWeights,res,flag,info] = fmincon(objective, PhiWeights0, [], [], Aeq, beq, [], [], [], opts);
    obj.PhiWeights = reshape(PhiWeights, [obj.n_basis, 2]);
    % report
    fprintf('Optimization finished with flag %d after %d iterations, final objective value = %e\n', flag, info.iterations, res);
    disp(info); 
    %}
end