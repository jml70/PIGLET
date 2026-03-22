function [U, p, gradp, del2U, dUdx, dUdy, dUdz] = taylorgreen(xyz, ABC, abc)
    % [U, gradp, del2U] = taylorgreen(xyz, ABC, abc)
    % 
    % computes the Taylor-Green vortex initial condition 
    % for the incompressible Navier-Stokes equations
    % 
    % U(x,y,z) = ( A sin(ax)cos(by)cos(cz),
    %              B cos(ax)sin(by)cos(cz),
    %              C cos(ax)cos(by)sin(cz) )
    % the amplitudes A,B,C and wavenumbers a,b,c must satisfy
    %   a*A + b*B + c*C = 0
    % for incompressibility
    % 
    % The pressure field p(x,y,z) is given by
    % p = ( A^2*(a^2/(b^2+c^2)*cos(2*b*y)*cos(2*c*z) - cos(2*a*x)) 
    %     + B^2*(b^2/(a^2+c^2)*cos(2*a*x)*cos(2*c*z) - cos(2*b*y)) 
    %     + C^2*(c^2/(a^2+b^2)*cos(2*a*x)*cos(2*b*y) - cos(2*c*z)) / 8;
    %
    % The pressure gradient gradp = (dp/dx, dp/dy, dp/dz) 
    % and the Laplacian of the velocity field del2U = (del^2 u, del^2 v, del^2 w)
    % are also computed
    % 
    % Reference:
    % Taylor, G. I., & Green, A. E. (1937). 
    % Mechanism of the production of small eddies from large ones. 
    % Proceedings of the Royal Society of London. Series A - Mathematical and Physical Sciences, 158(895), 499-521.
    % https://doi.org/10.1098/rspa.1937.0036
    % 
    % Inputs:
    %   xyz   (3,:) coordinates to evaluate field quantities at
    %   ABC   (3,1) scalar amplitudes of velocity components
    %   abc   (3,1) wavenumbers in x1,x2,x3 directions
    % Outputs:
    %   U     (3,:) velocity field at xyz
    %   p     (1,:) pressure field at xyz
    %   gradp (3,:) pressure gradient at xyz
    %   del2U (3,:) Laplacian of velocity field at xyz
    arguments
        xyz     (3,:)   double {mustBeReal}
        ABC     (3,1)   double {mustBeReal}
        abc     (3,1)   double {mustBeReal}
    end
    %% check continuity condition
    assert(abs(dot(ABC,abc)) < 1e-10, 'Mass continuity requires Aa + Bb + Cc = 0');

    %% unpack inputs
    A = ABC(1); B = ABC(2); C = ABC(3);
    a = abc(1); b = abc(2); c = abc(3);
    x = xyz(1,:); 
    y = xyz(2,:); 
    z = xyz(3,:);

    %% compute velocity field
    % Equation (12) in Taylor and Green (1937)
    U = [ A * cos(a*x) .* sin(b*y) .* sin(c*z);
          B * sin(a*x) .* cos(b*y) .* sin(c*z);
          C * sin(a*x) .* sin(b*y) .* cos(c*z)];
    % velocity gradient
    dUdx = [-A.*a.*sin(a.*x).*sin(b.*y).*sin(c.*z);
             B.*a.*cos(a.*x).*cos(b.*y).*sin(c.*z);
             C.*a.*cos(a.*x).*cos(c.*z).*sin(b.*y)];
    dUdy = [ A.*b.*cos(a.*x).*cos(b.*y).*sin(c.*z);
            -B.*b.*sin(a.*x).*sin(b.*y).*sin(c.*z);
             C.*b.*cos(b.*y).*cos(c.*z).*sin(a.*x)];
    dUdz = [ A.*c.*cos(a.*x).*cos(c.*z).*sin(b.*y);
             B.*c.*cos(b.*y).*cos(c.*z).*sin(a.*x);
            -C.*c.*sin(a.*x).*sin(b.*y).*sin(c.*z)];

    %% compute pressure field
    % Equation (17) in Taylor and Green (1937)
    p = ( A^2*(a^2/(b^2+c^2)*cos(2*b*y).*cos(2*c*z) - cos(2*a*x)) ...
        + B^2*(b^2/(a^2+c^2)*cos(2*a*x).*cos(2*c*z) - cos(2*b*y)) ...
        + C^2*(c^2/(a^2+b^2)*cos(2*a*x).*cos(2*b*y) - cos(2*c*z)) ) / 8;

    %% compute pressure gradient
    % dp/dx = (a*sin(2*a*x)*A^2)/4 - (C^2*a*c^2*cos(2*b*y)*sin(2*a*x))/(4*a^2 + 4*b^2) - (B^2*a*b^2*cos(2*c*z)*sin(2*a*x))/(4*a^2 + 4*c^2)
    % dp/dy = (b*sin(2*b*y)*B^2)/4 - (C^2*b*c^2*cos(2*a*x)*sin(2*b*y))/(4*a^2 + 4*b^2) - (A^2*a^2*b*cos(2*c*z)*sin(2*b*y))/(4*b^2 + 4*c^2)
    % dp/dz = (c*sin(2*c*z)*C^2)/4 - (B^2*b^2*c*cos(2*a*x)*sin(2*c*z))/(4*a^2 + 4*c^2) - (A^2*a^2*c*cos(2*b*y)*sin(2*c*z))/(4*b^2 + 4*c^2)
    dpdx = (a*sin(2*a*x)*A^2)/4 - (C^2*a*c^2*cos(2*b*y).*sin(2*a*x))/(4*a^2 + 4*b^2) - (B^2*a*b^2*cos(2*c*z).*sin(2*a*x))/(4*a^2 + 4*c^2);
    dpdy = (b*sin(2*b*y)*B^2)/4 - (C^2*b*c^2*cos(2*a*x).*sin(2*b*y))/(4*a^2 + 4*b^2) - (A^2*a^2*b*cos(2*c*z).*sin(2*b*y))/(4*b^2 + 4*c^2);
    dpdz = (c*sin(2*c*z)*C^2)/4 - (B^2*b^2*c*cos(2*a*x).*sin(2*c*z))/(4*a^2 + 4*c^2) - (A^2*a^2*c*cos(2*b*y).*sin(2*c*z))/(4*b^2 + 4*c^2);
    gradp= [dpdx; dpdy; dpdz];

    %% compute Laplacian of velocity field
    % del^2 u = - (a^2 + b^2 + c^2) * u
    del2U = - (a^2 + b^2 + c^2) * U;
end