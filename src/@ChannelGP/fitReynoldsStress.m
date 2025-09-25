function uiuj_mean = fitReynoldsStress(obj, lambdaU, options)
    % fitReynoldsStress(lambda)
    %
    % fit Reynolds stress profile directly from training data
    % using penalised spline regression
    %
    % Input:
    %   lambda      (1,1)   smoothness penalty, >=0
    % Optional input arguments:
    %   ApplyBC     (1,1)   logical, if true apply wall boundary conditions
    %   Symmetric   (1,1)   logical, if true apply turbulent channel flow symmetries
    % Output:
    %   uiuj_mean   (length(x1vec), 3, 3)   mean Reynolds stress profile on obj.x1vec grid
    arguments
        obj                 (1,1)   ChannelGP
        lambdaU             (1,1)   double {mustBeNonnegative} = 0
        options.ApplyBC     (1,1)   logical = false % if true, apply wall boundary conditions
        options.Symmetric   (1,1)   logical = false % if true, apply turbulent channel flow symmetries
    end

    %% construct derivative penalty on knots
    % note: this weights all knots equally, so curvature penalty is strongest
    % near wall
    fprintf('fitting reynolds stress:\n');
    % define second order gradient penalty
    D2_x1           = obj.splinebasis(unique(obj.knots{1}), 2);
    DtD             = D2_x1.' * D2_x1;
    % evaluate spline fit
    Sigma           = obj.CtC_UU + lambdaU * DtD;
    fprintf('    rcond(Sigma) = %g\n', rcond(full(Sigma)));
    fprintf('    rcond(C''C) = %g\n', rcond(full(obj.CtC_UU)));
    
    %% define wall boundary condition
    % add symmetry condition for wall
    % B(x)*alpha = 0 at x=x_wall
    if isempty(obj.xwall)
        options.ApplyBC = false;
    end
    B0_wall         = obj.splinebasis(obj.xwall, 0); % basis function
    B1_wall         = obj.splinebasis(obj.xwall, 1); % first derivative
    uu_wall         = zeros(length(obj.xwall), 1);
   
    %% define linear equality constraints
    A_bc            = [];
    b_bc            = [];
    if options.ApplyBC
        A_bc        = [B0_wall; B1_wall];
        b_bc        = [uu_wall; uu_wall];
    end

    %% solve regularised system with equality constraints
    obj.alphaUU     = zeros(obj.n_basis(1),3,3);
    for i = 1 : 3
        for j = 1 : 3
            objective   = @(x) quadratic_objective(x, Sigma, obj.CtY_UU(:,i,j));
            if i == j
                lb      = zeros(obj.n_basis(1),1);% coefficients must all be positive
            else
                lb      = [];
            end
            alpha0      = Sigma \ obj.CtY_UU(:,i,j);% least squares initial guess
            opts         = optimoptions('fmincon',...
                'MaxIterations', 1e5, ... 
                'MaxFunctionEvaluations', 1e6,...
                'Algorithm', 'interior-point', ...
                'SpecifyObjectiveGradient', true, ...
                'EnableFeasibilityMode', false,...
                'ConstraintTolerance', 1e-6, ...
                'Display', 'final-detailed');
            opts.HessianFcn = @(x,lam) (Sigma+Sigma');
            alpha       = fmincon(objective, alpha0, A_bc, b_bc, [], [], lb, [], [], opts);
            obj.alphaUU(:,i,j)=alpha;
        end
    end
    
    %% apply turbulent channel flow symmetries
    if options.Symmetric
        % zero out asymmetric contributions to Reynolds stress
        obj.alphaUU(:,1,3) = 0;
        obj.alphaUU(:,3,1) = 0;
        obj.alphaUU(:,2,3) = 0;
        obj.alphaUU(:,3,2) = 0;
    end

    %% evaluate on x1 grid
    B0_x1           = full(obj.splinebasis(obj.x1vec, 0));
    uiuj_mean       = pagemtimes(full(B0_x1), obj.alphaUU);
end
