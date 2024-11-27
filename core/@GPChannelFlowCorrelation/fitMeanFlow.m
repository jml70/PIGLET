function [U_mean] = fitMeanFlow(obj, lambdaU)
    % fitMeanFlow(lambda)
    %
    % fit correlation function to training data for mean flow
    %
    % Input:
    %   lambda      (1,1)   smoothness penalty, >=0
    arguments
        obj         (1,1)   GPChannelFlowCorrelation
        lambdaU     (1,1)   double {mustBeNonnegative} = 0
    end

    %% construct derivative penalty on knots
    % note: this weights all knots equally, so curvature penalty is strongest
    % near wall
    fprintf('fitting mean flow:\n');
    % define second order gradient penalty
    D2_x1           = obj.splinebasis(unique(obj.knots{1}), 2);
    DtD             = D2_x1.' * D2_x1;
    % evaluate spline fit
    Sigma           = obj.CtC_U + lambdaU * DtD;
    fprintf('    rcond(Sigma) = %g\n', rcond(full(Sigma)));
    fprintf('    rcond(C''C) = %g\n', rcond(full(obj.CtC_U)));
    
    %% define wall boundary condition
    % add symmetry condition for wall
    % B(x)*alpha = 0 at x=x_wall
    B0_wall         = obj.splinebasis(obj.xwall, 0);        % zeroth derivative at wall
    B1_centre       = obj.splinebasis(obj.x1vec(end), 1);   % first derivative at centreline
    A_bc            = [B0_wall; B1_centre];
    b_bc            = [0;0];

    %% solve regularised system with linear equality constraints
    % constrained solution using lsqlineq
    obj.alphaU      = zeros(obj.n_basis(1), 3);
    opts            = optimoptions('fmincon',...
        'MaxIterations', 1e5, ... 
        'MaxFunctionEvaluations', 1e6,...
        'Algorithm', 'interior-point', ...
        'SpecifyObjectiveGradient', true, ...
        'EnableFeasibilityMode', false,...
        'ConstraintTolerance', 1e-6, ...
        'Display', 'final-detailed');
    opts.HessianFcn = @(x,lam) (Sigma+Sigma');
    % boundary conditions
    
    % only streamwise component is nonzero
    objective       = @(x) quadratic_objective(x, Sigma, obj.CtY_U(:,2));
    alpha0          = Sigma \ obj.CtY_U(:,2);
    obj.alphaU(:,2) = fmincon(objective, alpha0, A_bc, b_bc, [], [], [], [], [], opts);
    
    %% evaluate on x1 grid
    B0_x1           = obj.splinebasis(obj.x1vec, 0);
    U_mean          = B0_x1 * obj.alphaU;
end
