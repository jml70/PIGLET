function [p_field, Q, L, dQdU] = INSEpressure(u_field, p_BC, dx1, dx2, dx3)
    % [p, Q, dQdU] = INSEpressure(x1, x2, x3, u_field, p_BC)
    % 
    % evaluate pressure field and pressure laplacian Q given velocity field
    % u_field and pressure boundary condition p_BC
    %
    % Input:
    %   u_field (:,:,:,3)   % velocity field
    %   p_BC    (:,1)       % pressure information, sampled on the solution boundary 
    %   dx1     (1,1)       x1 spacing
    %   dx2     (1,1)       x2 spacing
    %   dx3     (1,1)       x3 spacing
    % Output:
    %   p_field (:,:,:)     pressure field evaluated on grid
    %   Q       (:,:,:)     Q evaluated 
    arguments
        u_field (:,:,:,3)   % velocity field
        p_BC    (:,1)       % pressure information, sampled on the solution boundary 
        dx1     (1,1) 
        dx2     (1,1)
        dx3     (1,1)
    end
    
    %% grid
    n_grid  = size(u_field, 1:3);

    %% solve for pressure field
    [Q,dQdU]    = qfield(u_field, dx1, dx2, dx3);
    % extract interior points only
    interior= true(n_grid);
    interior([1 end],:,:)=false;
    interior(:,[1 end],:)=false;
    interior(:,:,[1 end])=false;
    Q_int       = Q(interior(:));
    % construct Laplace equation
    [DEL, BC]   = laplace_operator_o2(n_grid, [dx1 dx2 dx3]);
    % solve for pressure field
    L           = [DEL;BC];
    p_field     = L \ [Q_int; p_BC];
    %p_field     = lsqr(L, [Q_int; p_BC]);
    p_field     = reshape(p_field, n_grid);
end